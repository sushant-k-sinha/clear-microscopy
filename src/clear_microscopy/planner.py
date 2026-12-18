"""Recommending measurements: which candidate to measure next, with which instrument, and when to stop.

A Gaussian process over candidates models the hidden value from cheap features and position,
``log y = phi^T beta + f(x, y) + noise``, with a Bayesian-linear term in the features, a spatial RBF residual and
hyper-parameters chosen by marginal likelihood on the candidates measured so far. Until ``k`` candidates are
measured the planner explores (upper confidence bound); afterwards it measures the candidate most likely to beat the
current k-th best value per second of AFM time, and stops when the expected number of unmeasured candidates that
would still enter the top k falls below ``delta`` and the model predicts held-out measurements well enough.

With two unknowns per tile (the brass request: is the tile Cu-rich, and how rough is it) the planner also chooses
the instrument. Membership of tile i in the answer has probability ``m = q p`` (q: Cu-rich, p: beats the k-th best).
With ``u(m) = m (1 - m)``, an EDS spot removes ``u(q p) - q u(p)`` in expectation and an AFM tile
``u(q p) - p u(q)``; a higher-resolution scan reveals native-resolution features whose value is what they predict
beyond the survey (the leave-one-out residual of the process), so it shrinks a tile's variance by a fraction
``1 - rho^2`` and is worth taking only when that pays per second. Everything is evaluated by replay on recorded data:
the AFM value of a candidate is revealed only when the planner measures it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from .queries import SurveyProblem, Universe

SKILL_MIN = 0.4  # stop only if the model predicts held-out measured candidates this well (LOO correlation)
POLICIES = ("random", "raster", "greedy_proxy", "spatial_gp", "ours")
INSTRUMENT_POLICIES = ("afm_only", "eds_first", "voi")


def _rbf(positions, length):
    d2 = ((positions[:, None, :] - positions[None, :, :]) ** 2).sum(-1)
    return np.exp(-0.5 * d2 / length**2)


class TileGP:
    """Gaussian process over candidates: Bayesian-linear in cheap features, spatial RBF residual, constant."""

    GRID = {"a_lin": (0.0, 0.3, 1.0), "a_sp": (0.1, 0.5, 1.0), "ell": (1.5, 4.0, 10.0), "noise": (0.05, 0.3)}
    DEFAULT = {"a_lin": 0.5, "a_sp": 0.5, "ell": 4.0, "noise": 0.1}

    def __init__(self, features, positions_um, log: bool = True, use_features: bool = True, use_space: bool = True):
        f = np.asarray(features, dtype=np.float64) if features is not None else np.zeros((len(positions_um), 0))
        self.phi = (
            np.nan_to_num((f - np.nanmean(f, 0)) / (np.nanstd(f, 0) + 1e-12))
            if f.size
            else np.zeros((len(positions_um), 0))
        )
        self.positions = np.asarray(positions_um, dtype=np.float64)
        self.log = log
        self.use_features = use_features and self.phi.shape[1] > 0
        self.use_space = use_space
        self.linear = self.phi @ self.phi.T / max(1, self.phi.shape[1])
        self._rbf_cache = {}
        self.h = dict(self.DEFAULT)

    def _kernel(self, h, rows=None, cols=None):
        """Covariance between candidate sets (all candidates by default)."""
        rows = slice(None) if rows is None else rows
        cols = slice(None) if cols is None else cols
        index = np.ix_(rows, cols) if not isinstance(rows, slice) else (rows, cols)
        if h["ell"] not in self._rbf_cache:
            self._rbf_cache[h["ell"]] = _rbf(self.positions, h["ell"])
        k = np.full(self.linear[index].shape, 0.3)
        if self.use_features:
            k = k + h["a_lin"] * self.linear[index]
        if self.use_space:
            k = k + h["a_sp"] * self._rbf_cache[h["ell"]][index]
        return k

    def transform(self, y):
        return np.log(np.maximum(y, 1e-3)) if self.log else np.asarray(y, dtype=np.float64)

    def fit(self, idx, y, refit: bool = True, scale=None) -> TileGP:
        """Condition on measured candidates ``idx`` with values ``y``.

        ``scale`` fixes the standardisation ``(mean, sd)``, for example from an unbiased space-filling start: adaptive
        sampling measures mostly high candidates, whose spread understates the population and makes every predictive
        sd too small.
        """
        idx = np.asarray(idx)
        z = self.transform(y)
        if scale is not None:
            self.mu0, self.sd0 = scale
        else:
            self.mu0 = z.mean()
            fallback = 0.5 if self.log else max(1e-3, np.abs(z).mean() + 1e-3)
            self.sd0 = z.std() if len(z) >= 3 and z.std() > 1e-6 else fallback
        self.idx, self.zs = idx, (z - self.mu0) / self.sd0
        if refit and len(idx) >= 6:
            best = None
            for a_lin in self.GRID["a_lin"] if self.use_features else (0.0,):
                for a_sp in self.GRID["a_sp"] if self.use_space else (0.0,):
                    for ell in self.GRID["ell"] if self.use_space else (4.0,):
                        for noise in self.GRID["noise"]:
                            h = {"a_lin": a_lin, "a_sp": a_sp, "ell": ell, "noise": noise}
                            lml = self._log_marginal(h)
                            if best is None or lml > best[0]:
                                best = (lml, h)
            self.h = best[1]
        return self

    def _measured_kernel(self, h):
        return self._kernel(h, self.idx, self.idx) + h["noise"] * np.eye(len(self.idx))

    def _log_marginal(self, h):
        try:
            chol = np.linalg.cholesky(self._measured_kernel(h))
        except np.linalg.LinAlgError:
            return -np.inf
        alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, self.zs))
        return float(-0.5 * self.zs @ alpha - np.log(np.diag(chol)).sum())

    def loo_residuals(self):
        """Closed-form leave-one-out residuals of the measured candidates, in standardised units."""
        inverse = np.linalg.inv(self._measured_kernel(self.h))
        return (inverse @ self.zs) / np.diag(inverse), inverse

    def loo_scale(self) -> float:
        """Widen predictive sds if held-out measured candidates miss by more than the model's own sd; never shrink."""
        if len(self.idx) < 6:
            return 1.0
        inverse = np.linalg.inv(self._measured_kernel(self.h))
        z = (inverse @ self.zs) / np.sqrt(np.diag(inverse))
        return float(max(1.0, np.sqrt(np.mean(z**2))))

    def loo_z(self):
        """Standardised leave-one-out residuals of the measured candidates, in the order of ``idx``."""
        inverse = np.linalg.inv(self._measured_kernel(self.h))
        return (inverse @ self.zs) / np.sqrt(np.diag(inverse))

    def loo_skill(self) -> float:
        """Leave-one-out correlation of predicted and measured values: do the cheap channels predict this property?"""
        if len(self.idx) < 6:
            return np.nan
        residual, _ = self.loo_residuals()
        loo = self.zs - residual
        return float(np.corrcoef(loo, self.zs)[0, 1]) if np.std(loo) > 0 else 0.0

    def predict(self, calibrate: bool = True):
        """Posterior mean and sd for every candidate, in the transformed (log) space."""
        k_diag = (
            0.3
            + (self.h["a_lin"] * np.diag(self.linear) if self.use_features else 0.0)
            + (self.h["a_sp"] if self.use_space else 0.0)
        )
        chol = np.linalg.cholesky(self._measured_kernel(self.h))
        k_cross = self._kernel(self.h, np.arange(len(self.positions)), self.idx)
        a = np.linalg.solve(chol, k_cross.T)
        mean = k_cross @ np.linalg.solve(chol.T, np.linalg.solve(chol, self.zs))
        var = np.clip(k_diag - (a * a).sum(0), 1e-9, None)
        factor = self.loo_scale() if calibrate else 1.0
        return self.mu0 + self.sd0 * mean, factor * self.sd0 * np.sqrt(var)


def _start(candidates, rng) -> int:
    return int(rng.integers(len(candidates)))


def _maximin(positions, first: int, n: int) -> list:
    """Space-filling design: start at ``first``, then repeatedly add the point farthest from all chosen ones."""
    chosen = [first]
    distance = np.full(len(positions), np.inf)
    while len(chosen) < n:
        distance = np.minimum(distance, np.hypot(*(positions - positions[chosen[-1]]).T))
        distance[chosen] = -1
        chosen.append(int(np.argmax(distance)))
    return chosen


def run_policy(
    universe: Universe,
    policy: str,
    k: int = 5,
    seed: int = 0,
    budget: int | None = None,
    delta: float = 0.2,
    beta: float = 2.0,
    start: int | None = None,
    n_init: int = 4,
    trace: bool = False,
    audit: int = 0,
) -> dict:
    """Replay one policy; returns the measurement order and the step at which the stopping rule fired (or None).

    Policies: ``random``, ``raster``, ``greedy_proxy`` (the obvious cheap proxy), ``greedy_oracle_proxy`` (the best
    single feature in hindsight, an upper bound that uses the truth), ``spatial_gp`` (position only) and ``ours``.
    With ``trace``, ``ours`` also returns, for every step after the first k measurements, the expected number of
    unmeasured candidates that beat the current k-th best and the model's leave-one-out skill (computed only where
    the expected number is below 1), so the stopping step for any ``delta`` can be found afterwards.

    ``audit`` adds that many uniformly random candidates after the space-filling start. The planner measures mostly
    candidates it predicts high, so residuals on measured candidates understate its errors on the rest; the
    leave-one-out residuals of the random audit candidates do not, and the predictive sds are widened by the factor
    by which they exceed the model's own calibration.
    """
    c = universe.candidates
    n = len(c)
    budget = budget or n
    rng = np.random.default_rng(seed)
    y = c.truth.to_numpy()
    start = _start(c, rng) if start is None else start
    if policy == "random":
        rest = [t for t in rng.permutation(n) if t != start]
        return {"order": [start] + rest[: budget - 1], "stop_step": None}
    if policy == "raster":
        return {"order": list(np.lexsort((c.j.to_numpy(), c.i.to_numpy())))[:budget], "stop_step": None}
    if policy in ("greedy_proxy", "greedy_oracle_proxy"):
        column = universe.proxy_col
        if policy == "greedy_oracle_proxy":
            column = max(universe.feature_cols, key=lambda col: spearmanr(c[col], y).correlation)
        score = c[column].to_numpy() + 1e-9 * rng.standard_normal(n)
        rest = [t for t in np.argsort(-score) if t != start]
        return {"order": [start] + rest[: budget - 1], "stop_step": None}
    gp = TileGP(
        c[universe.feature_cols].to_numpy(float),
        c[["x_um", "y_um"]].to_numpy(),
        log=universe.use_log,
        use_features=policy == "ours",
        use_space=True,
    )
    costs = universe.costs(c)
    order = _maximin(c[["x_um", "y_um"]].to_numpy(), start, max(1, n_init)) if policy == "ours" else [start]
    audited = []
    if policy == "ours" and audit:
        remaining = np.setdiff1d(np.arange(n), order)
        audited = [int(t) for t in rng.choice(remaining, size=min(audit, len(remaining)), replace=False)]
        order = order + audited
    seen = np.zeros(n, bool)
    seen[order] = True
    scale = None
    if policy == "ours" and n_init >= 3:  # value scale fixed from the unbiased space-filling start
        z0 = gp.transform(y[order])
        scale = (z0.mean(), max(z0.std(), 0.25 if gp.log else 1e-3))
    stop_step = None
    steps = []
    while len(order) < budget:
        gp.fit(order, y[order], scale=scale)
        mu, sd = gp.predict()
        if audited and len(order) >= 6:
            z = gp.loo_z()[[order.index(t) for t in audited]]
            sd = sd * max(1.0, float(np.sqrt(np.mean(z**2))) / gp.loo_scale())
        unseen = np.flatnonzero(~seen)
        if len(order) < k:
            score = mu[unseen] + beta * sd[unseen]
        else:
            tau = np.sort(gp.transform(y[order]))[-k]
            p_beat = norm.sf((tau - mu[unseen]) / sd[unseen])
            expected = float(p_beat.sum())
            if trace:
                steps.append((len(order), expected, gp.loo_skill() if expected < 1.0 else np.nan))
            if stop_step is None and expected < delta and not gp.loo_skill() < SKILL_MIN:
                stop_step = len(order)
            score = p_beat / costs[unseen] + 1e-12 * (mu[unseen] + beta * sd[unseen])
        nxt = int(unseen[np.argmax(score)])
        order.append(nxt)
        seen[nxt] = True
    out = {"order": order, "stop_step": stop_step}
    if trace:
        out["trace"] = steps
    return out


def stop_step(trace, delta: float):
    """The step at which the stopping rule fires for ``delta``, from a ``run_policy(..., trace=True)`` trace."""
    for step, expected, skill in trace:
        if expected < delta and not skill < SKILL_MIN:
            return step
    return None


def recall_curve(universe: Universe, order, k: int):
    """Fraction of the true top k measured after each step."""
    top = set(np.argsort(-universe.candidates.truth.to_numpy())[:k])
    return np.cumsum([o in top for o in order]) / k


def value_curve(universe: Universe, order, k: int):
    """Value of the best k measured so far: 0 = k median candidates, 1 = the true top k (clipped at 0)."""
    y = universe.candidates.truth.to_numpy()
    base = np.median(y)
    low, high = k * base, np.sort(y)[-k:].sum()
    best, out = [], []
    for o in order:
        best = sorted(best + [y[o]])[-k:]
        out.append(max(0.0, (sum(best) + (k - len(best)) * base - low) / (high - low)))
    return np.array(out)


def replay(universe: Universe, k: int = 5, seeds=range(20), policies=POLICIES, delta: float = 0.2) -> pd.DataFrame:
    """Every policy over many seeds (one random start per seed, shared by all policies except raster)."""
    c = universe.candidates
    costs = universe.costs(c)
    rows = []
    for s in seeds:
        start = _start(c, np.random.default_rng(10_000 + s))
        for policy in policies:
            r = run_policy(universe, policy, k=k, seed=s, delta=delta, start=None if policy == "raster" else start)
            recall, value = recall_curve(universe, r["order"], k), value_curve(universe, r["order"], k)
            minutes = np.cumsum(costs[r["order"]]) / 60
            full = int(np.argmax(recall >= 1.0)) + 1 if (recall >= 1.0).any() else None
            stop = r["stop_step"]
            rows.append(
                {
                    "seed": s,
                    "policy": policy,
                    "stop_step": stop,
                    "tiles_to_full_recall": full,
                    "minutes_to_full_recall": float(minutes[full - 1]) if full else np.nan,
                    "stop_minutes": float(minutes[stop - 1]) if stop else np.nan,
                    "recall": recall.tolist(),
                    "value": value.tolist(),
                }
            )
    return pd.DataFrame(rows)


def summarize(universe: Universe, runs: pd.DataFrame, k: int) -> pd.DataFrame:
    """Per policy: minutes to find the whole top k (median over seeds), and recall and value when ``ours`` stops."""
    ours_stop = runs[runs.policy == "ours"].set_index("seed").stop_step
    rows = []
    for policy, d in runs.groupby("policy", sort=False):
        at_stop = [
            (r.recall[int(ours_stop[r.seed]) - 1], r.value[int(ours_stop[r.seed]) - 1])
            for r in d.itertuples()
            if pd.notna(ours_stop.get(r.seed))
        ]
        rows.append(
            {
                "policy": policy,
                "candidates": len(universe.candidates),
                "k": k,
                "minutes_to_all_top_k": float(np.nanmedian(d.minutes_to_full_recall)),
                "tiles_to_all_top_k": float(np.nanmedian(d.tiles_to_full_recall)),
                "recall_when_ours_stops": float(np.mean([a for a, _ in at_stop])) if at_stop else np.nan,
                "value_when_ours_stops": float(np.mean([b for _, b in at_stop])) if at_stop else np.nan,
                "ours_stop_tiles": float(ours_stop.median()) if policy == "ours" else np.nan,
            }
        )
    return pd.DataFrame(rows)


def recommend(
    universe: Universe,
    measured: dict,
    k: int = 5,
    n_next: int = 5,
    delta: float = 0.2,
    n_init: int = 4,
    beta: float = 1.96,
):
    """The planner's decision mid-session, for a person or an agent.

    ``measured`` maps candidate row index to measured value, in measurement order. Before ``n_init`` measurements the
    plan is the space-filling start (first candidate: the best cheap proxy). Afterwards the next candidates are ranked
    by the probability of beating the current k-th best value (top-k goal) or by how ambiguous they are about the
    threshold (threshold goal: a candidate is reported above it only once measured). Returns (next measurements,
    answer so far, status).
    """
    c = universe.candidates.copy()
    positions = c[["x_um", "y_um"]].to_numpy()
    costs = universe.costs(c)
    actions = np.array(universe.actions(c), dtype=object)
    idx = list(measured)
    if len(idx) < n_init:
        first = idx[0] if idx else int(c[universe.proxy_col].to_numpy().argmax())
        plan = [t for t in _maximin(positions, first, n_init) if t not in measured][:n_next]
        nxt = c.loc[plan, ["id", "x_um", "y_um", universe.proxy_col]].assign(
            action=[actions[i] + " (space-filling start)" for i in plan], minutes=costs[plan] / 60
        )
        answer = c.loc[idx].assign(measured=list(measured.values())).sort_values("measured", ascending=False)
        status = {
            "stop": False,
            "measured": len(idx),
            "minutes_spent": float(costs[idx].sum() / 60),
            "note": f"space-filling start ({len(idx)} of {n_init}): fixes the value scale before the model ranks",
        }
        if universe.goal == "threshold":
            above = answer[answer["measured"] > universe.threshold]
            status |= {
                "threshold": float(universe.threshold),
                "ambiguous": int(len(c) - len(idx)),
                "above_measured": int(len(above)),
            }
            return nxt, above[["id", "x_um", "y_um", "measured"]].assign(status="above (measured)"), status
        return nxt, answer[["id", "x_um", "y_um", "measured"]].head(k), status
    gp = TileGP(c[universe.feature_cols].to_numpy(float), positions, log=universe.use_log)
    values = np.array([measured[i] for i in idx])
    z0 = gp.transform(values[:n_init])
    gp.fit(idx, values, scale=(z0.mean(), max(z0.std(), 0.25 if gp.log else 1e-3)))
    mu, sd = gp.predict()
    back = np.exp if gp.log else (lambda v: v)
    seen = np.zeros(len(c), bool)
    seen[idx] = True
    skill = gp.loo_skill()
    trusted = not skill < SKILL_MIN
    c = c.assign(estimate=back(mu), estimate_low=back(mu - 1.645 * sd), estimate_high=back(mu + 1.645 * sd))
    status = {
        "measured": len(idx),
        "minutes_spent": float(costs[idx].sum() / 60),
        "model_skill": skill,
        "note": "" if trusted else "the cheap channels do not predict this property here yet; keep measuring",
    }
    if universe.goal == "threshold":
        level = gp.transform(universe.threshold)
        low, high = mu - beta * sd, mu + beta * sd
        measured_values = np.full(len(c), np.nan)
        measured_values[idx] = values
        label = np.where(
            seen,
            np.where(measured_values > universe.threshold, "above (measured)", "below (measured)"),
            np.where(low > level, "above (predicted)", np.where(high < level, "below (predicted)", "ambiguous")),
        )
        ambiguity = np.where(label == "ambiguous", np.minimum(high - level, level - low), -np.inf)
        queue = [i for i in np.argsort(-(ambiguity / costs)) if label[i] == "ambiguous"]
        queue += [i for i in np.argsort(-(low - level) / costs) if label[i] == "above (predicted)"]
        c = c.assign(status=label, measured=measured_values)
        unresolved = int((label == "ambiguous").sum() + (label == "above (predicted)").sum())
        status |= {
            "stop": bool(unresolved == 0 and trusted),
            "threshold": float(universe.threshold),
            "ambiguous": int((label == "ambiguous").sum()),
            "above_measured": int((label == "above (measured)").sum()),
        }
        nxt = c.iloc[queue[:n_next]][["id", "x_um", "y_um", "estimate", "estimate_low", "estimate_high", "status"]]
        answer = c[np.isin(label, ["above (measured)", "above (predicted)"])][
            ["id", "x_um", "y_um", "status", "measured", "estimate"]
        ]
        return nxt.assign(action=actions[nxt.index], minutes=costs[nxt.index] / 60), answer, status
    if len(idx) >= k:
        p_beat = np.where(seen, np.nan, norm.sf((np.sort(gp.transform(values))[-k] - mu) / sd))
    else:
        p_beat = np.where(seen, np.nan, 1.0)
    expected_misses = float(np.nansum(p_beat)) if len(idx) >= k else np.inf
    c = c.assign(p_beats_kth=p_beat)
    status |= {"stop": bool(expected_misses < delta and trusted), "expected_misses": expected_misses}
    nxt = c[~seen].sort_values(["p_beats_kth", "estimate_high"], ascending=False).head(n_next)
    answer = c[seen].assign(measured=[measured[i] for i in c.index[seen]]).sort_values("measured", ascending=False)
    columns = ["id", "x_um", "y_um", "estimate", "estimate_low", "estimate_high", "p_beats_kth"]
    return (
        nxt[columns].assign(action=actions[nxt.index], minutes=costs[nxt.index] / 60),
        answer[["id", "x_um", "y_um", "measured"]].head(k),
        status,
    )


def _u(m):
    return m * (1 - m)


class InstrumentPlanner:
    """Chooses an EDS spot, an AFM tile or a higher-resolution scan for the brass request, one action at a time."""

    def __init__(self, problem: SurveyProblem, k: int = 5, delta: float = 0.3, n_init: int = 4, q_known=(0.01, 0.99)):
        self.problem, self.k, self.delta, self.n_init = problem, k, delta, n_init
        t = problem.tiles
        self.q = t.q_survey.to_numpy(float).copy()
        self.q[self.q <= q_known[0]] = 0.0
        self.q[self.q >= q_known[1]] = 1.0
        self.measured = {}  # tile -> AFM roughness
        self.zoomed = set()
        self.minutes = 0.0
        self.log = []
        self.gp = TileGP(
            t[problem.feature_cols].to_numpy(float), t[["x_um", "y_um"]].to_numpy(float), log=problem.use_log
        )
        self.fine = t[problem.fine_cols].to_numpy(float) if problem.fine_cols else None
        self._mu = self._sd = None
        self._z_tau = -np.inf
        self.skill = np.nan

    def zoom_model(self, n0: int = 4, ridge: float = 3.0):
        """What a zoom adds beyond the survey: a ridge model of the process's leave-one-out residual from native
        features, trained on AFM-measured tiles. Returns the predicted residual (in units of the residual spread) and
        the unexplained fraction ``rho``, shrunk towards 1 (a zoom that explains nothing) with ``n0`` pseudo-counts;
        ``(None, 1.0)`` until six tiles are measured."""
        g = self.gp
        if self.fine is None or not hasattr(g, "idx") or len(g.idx) < 6:
            return None, 1.0
        residual = g.sd0 * g.loo_residuals()[0]
        x = self.fine[g.idx]
        mean, sd = x.mean(0), x.std(0) + 1e-12
        design = np.column_stack([np.ones(len(residual)), (x - mean) / sd])
        penalty = ridge * np.eye(design.shape[1])
        penalty[0, 0] = 0.0
        inverse = np.linalg.inv(design.T @ design + penalty)
        spread = np.sqrt(np.mean(residual**2)) + 1e-12
        weights = inverse @ design.T @ (residual / spread)
        leverage = np.einsum("ij,jk,ik->i", design, inverse, design)
        loo = (residual / spread - design @ weights) / np.maximum(1 - leverage, 1e-6)
        s_r = float(np.sqrt((n0 + np.sum(loo**2)) / (n0 + len(residual))))
        full = np.column_stack([np.ones(len(self.fine)), (np.nan_to_num(self.fine, nan=0.0) - mean) / sd])
        return full @ weights, min(1.0, s_r)

    def p_above(self):
        """Probability that each tile beats the k-th best qualifying tile (estimated from the model before k exist)."""
        n = len(self.q)
        if len(self.measured) < 2:
            return np.full(n, 0.5)
        idx = list(self.measured)
        values = np.array([self.measured[i] for i in idx])
        z0 = self.gp.transform(values[: self.n_init])
        self.gp.fit(idx, values, refit=len(idx) >= 6, scale=(z0.mean(), max(z0.std(), 0.25 if self.gp.log else 1e-3)))
        mu, sd = self.gp.predict()
        if self.zoomed and self.gp.log:
            r, rho = self.zoom_model()
            if r is not None and rho < 1:
                for i in self.zoomed - set(self.measured):  # the zoom explains 1 - rho^2 of this tile's variance
                    mu[i] = mu[i] + r[i] * sd[i]
                    sd[i] = sd[i] * rho
        estimate = (np.exp(mu) if self.gp.log else mu.copy()).copy()
        for i, v in self.measured.items():
            estimate[i] = v
        plausible = np.where(self.q >= 0.5)[0]
        tau = np.sort(estimate[plausible])[-self.k] if len(plausible) >= self.k else -np.inf
        z_tau = (np.log(max(tau, 1e-3)) if self.gp.log else tau) if np.isfinite(tau) else -np.inf
        self._mu, self._sd, self._z_tau = mu, sd, z_tau
        p = norm.sf((z_tau - mu) / np.maximum(sd, 1e-6)) if np.isfinite(z_tau) else np.ones(n)
        for i, v in self.measured.items():
            p[i] = 1.0 if v >= tau else 0.0
        self.skill = self.gp.loo_skill()
        return p

    def membership(self):
        p = self.p_above()
        return self.q * p, p

    def expected_errors(self, m=None) -> float:
        """Expected number of misclassified tiles, ``sum min(m, 1 - m)``."""
        m = self.membership()[0] if m is None else m
        return float(np.sum(np.minimum(m, 1 - m)))

    def apply(self, action: str, i: int) -> None:
        t = self.problem.tiles
        if action == "afm":
            self.measured[i] = float(t.truth.iloc[i])
            self.minutes += self.problem.cost_afm_s / 60
        elif action == "zoom":
            self.zoomed.add(i)
            self.minutes += self.problem.cost_zoom_s / 60
        else:
            self.q[i] = float(t.q_true.iloc[i])
            self.minutes += self.problem.cost_eds_s / 60
        self.log.append((action, int(i), round(self.minutes, 2)))

    def action_values(self, m, p, zoom: bool = False) -> dict:
        """Expected uncertainty removed per second by each action on each tile (-inf where it does not apply)."""
        unmeasured = np.array([i not in self.measured for i in range(len(self.q))])
        ambiguous = (self.q > 0) & (self.q < 1)
        values = {
            "eds": np.where(ambiguous, _u(m) - self.q * _u(p), -np.inf) / self.problem.cost_eds_s,
            "afm": np.where(unmeasured & (self.q > 0), _u(m) - p * _u(self.q) + 1e-9 * p, -np.inf)
            / self.problem.cost_afm_s,
        }
        if zoom:
            values["zoom"] = self.zoom_value(m, unmeasured)
        return values

    def zoom_value(self, m, unmeasured, n_nodes: int = 12):
        """Expected drop in ``u(q p)`` per second from a zoom: before it, the mean shifts by ``N(0, sd^2 (1 - rho^2))``
        (law of total variance); after it, the sd is ``sd rho``."""
        r, rho = self.zoom_model()
        n = len(self.q)
        if r is None or rho >= 1 or self._mu is None or not np.isfinite(self._z_tau):
            return np.full(n, -np.inf)
        mu, sd = self._mu, np.maximum(self._sd, 1e-6)
        shift_sd, sd_after = sd * np.sqrt(1 - rho**2), sd * rho
        nodes, weights = np.polynomial.hermite.hermgauss(n_nodes)
        mu_after = mu[:, None] + np.sqrt(2) * shift_sd[:, None] * nodes[None, :]
        p_after = norm.sf((self._z_tau - mu_after) / sd_after[:, None])
        expected = (weights[None, :] * _u(self.q[:, None] * p_after)).sum(1) / np.sqrt(np.pi)
        eligible = unmeasured & (self.q > 0) & np.array([i not in self.zoomed for i in range(n)]) & (shift_sd > 0)
        return np.where(eligible, _u(m) - expected, -np.inf) / self.problem.cost_zoom_s

    def next_action(self, policy: str = "voi"):
        n = len(self.q)
        if len(self.measured) < self.n_init:  # space-filling AFM start on plausible tiles fixes the value scale
            positions = self.problem.tiles[["x_um", "y_um"]].to_numpy(float)
            plausible = np.where(self.q > 0.2)[0] if (self.q > 0.2).sum() >= self.n_init else np.arange(n)
            proxy = self.problem.tiles[self.problem.feature_cols[0]].to_numpy()
            first = list(self.measured)[0] if self.measured else int(plausible[np.argmax(proxy[plausible])])
            if first in plausible:
                order = [
                    plausible[j]
                    for j in _maximin(positions[plausible], int(np.where(plausible == first)[0][0]), self.n_init)
                ]
            else:
                order = list(plausible[: self.n_init])
            for i in order:
                if i not in self.measured:
                    return "afm", int(i)
        m, p = self.membership()
        if policy in ("afm_only", "eds_first"):
            ambiguous = (self.q > 0) & (self.q < 1)
            if policy == "eds_first" and ambiguous.any():  # resolve every ambiguous class first
                return "eds", int(np.argmax(np.where(ambiguous, _u(self.q), -np.inf)))
            unmeasured = np.array([i not in self.measured for i in range(n)])
            score = np.where(unmeasured & (self.q > 0.5), _u(m) + 1e-9 * p, -np.inf) / self.problem.cost_afm_s
            return ("afm", int(np.argmax(score))) if np.isfinite(score.max()) else (None, None)
        values = self.action_values(m, p, zoom=policy == "voi_zoom")
        action, best = max(((a, v) for a, v in values.items()), key=lambda av: av[1].max())
        return (action, int(np.argmax(best))) if np.isfinite(best.max()) else (None, None)

    def answer(self) -> list:
        """The k best measured tiles among those believed Cu-rich."""
        confirmed = sorted(((v, i) for i, v in self.measured.items() if self.q[i] >= 0.5), reverse=True)
        return [i for _, i in confirmed[: self.k]]

    def candidate_table(self, n: int = 10, tile_um: float = 2.0, zoom: bool = True) -> pd.DataFrame:
        """Ranked candidates with location, size, composition probability, value estimate with a 90% interval, the
        probability of belonging to the answer, and the recommended next action with its time and expected value."""
        m, p = self.membership()
        values = self.action_values(m, p, zoom=zoom)
        costs = {"eds": self.problem.cost_eds_s, "afm": self.problem.cost_afm_s, "zoom": self.problem.cost_zoom_s}
        names = {"eds": "EDS spot", "afm": "AFM tile", "zoom": "higher-resolution scan"}
        t = self.problem.tiles
        back = np.exp if self.gp.log else (lambda v: v)
        rows = []
        for i in range(len(t)):
            best = max(values, key=lambda a: values[a][i])
            per_second = values[best][i]
            measured = i in self.measured
            rows.append(
                {
                    "tile": int(t.id.iloc[i]),
                    "x_um": float(t.x_um.iloc[i]),
                    "y_um": float(t.y_um.iloc[i]),
                    "size_um2": tile_um**2,
                    "p_cu_rich": float(self.q[i]),
                    "roughness_nm": self.measured[i] if measured else float(back(self._mu[i])),
                    "roughness_low_nm": np.nan if measured else float(back(self._mu[i] - 1.645 * self._sd[i])),
                    "roughness_high_nm": np.nan if measured else float(back(self._mu[i] + 1.645 * self._sd[i])),
                    "measured": measured,
                    "p_in_answer": float(m[i]),
                    "next_action": names[best] if np.isfinite(per_second) else "none",
                    "action_s": costs[best] if np.isfinite(per_second) else np.nan,
                    "uncertainty_removed": float(per_second * costs[best]) if np.isfinite(per_second) else 0.0,
                }
            )
        table = pd.DataFrame(rows).sort_values(["p_in_answer", "uncertainty_removed"], ascending=False).head(n)
        return table.reset_index(drop=True).rename_axis("rank").reset_index().assign(rank=lambda d: d["rank"] + 1)


def run_instrument_policy(
    problem: SurveyProblem, policy: str = "voi", k: int = 5, delta: float = 0.3, skill_min: float = SKILL_MIN
) -> dict:
    """Run one instrument policy until no action is left, recording the state when the stopping rule first fires
    (expected misclassified tiles below ``delta``, ``k`` confirmed, model skill at least ``skill_min``). A true top-k
    tile counts as found once AFM-measured and with its class known (EDS-confirmed or certain from the survey)."""
    planner = InstrumentPlanner(problem, k=k, delta=delta)
    t = problem.tiles
    qualifies = t.q_true.to_numpy() > 0.5
    v = t.truth.to_numpy()
    top = np.where(qualifies)[0][np.argsort(-v[qualifies])][:k]
    true_top, best_sum = set(top), v[top].sum()

    def answer_stats():
        answer = planner.answer()
        return {
            "stop_hits": len(set(answer) & true_top),
            "stop_value_ratio": float(v[[a for a in answer if qualifies[a]]].sum() / best_sum) if answer else 0.0,
            "stop_fp": int(sum(1 for a in answer if not qualifies[a])),
        }

    def counts():
        return {f"stop_n_{a}": sum(1 for b, _, _ in planner.log if b == a) for a in ("afm", "eds", "zoom")}

    curve, stop = [], None
    for _ in range(4 * len(t)):
        if stop is None and len(planner.measured) >= planner.n_init:
            m, _ = planner.membership()
            if planner.expected_errors(m) < delta and len(planner.answer()) >= k and planner.skill >= skill_min:
                stop = {"stop_minutes": planner.minutes, **answer_stats(), **counts()}
        action, i = planner.next_action(policy)
        if action is None:
            break
        planner.apply(action, i)
        known = {j for j in planner.measured if planner.q[j] in (0.0, 1.0)}
        curve.append((planner.minutes, len(true_top & known & set(np.where(planner.q >= 0.5)[0])) / k))
    if stop is None:  # never stopped: report the end state
        stop = {
            "stop_minutes": np.nan,
            **answer_stats(),
            "stop_n_afm": np.nan,
            "stop_n_eds": np.nan,
            "stop_n_zoom": np.nan,
            "end_minutes": planner.minutes,
        }
    return {
        "policy": policy,
        "minutes_to_full_recall": next((mm for mm, r in curve if r >= 1.0), np.nan),
        "total_minutes": planner.minutes,
        "curve": curve,
        **stop,
    }
