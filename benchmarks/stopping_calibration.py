"""Is the planner's stopping rule honest? Realised misses at the stop against the rule's own threshold.

Protocol (fixed before the first run, Dec 17, 2026):
- Universes: the three sample requests (brass, polymer, wire; top 5; the recorded AFM as truth) and the
  public DKL-BEPS PbTiO3 grid (top 25; budget 150 measurements).
- Starts: every candidate as the first measurement for the three requests (62, 72 and 45 replays; once the first tile
  is fixed the planner is deterministic), and 100 random starts for DKL-BEPS (seeds 0-99).
- Rule: stop when the expected number of unmeasured candidates that beat the current k-th best falls below delta and
  the model's leave-one-out skill is not below 0.4. Delta in {0.05, 0.1, 0.2, 0.5}; 0.2 is the shipped default.
- At the stop: realised misses (true top-k candidates not yet measured), their mean with a bootstrap 95% interval,
  P(any miss) with a Wilson 95% interval, instrument minutes and the fraction of candidates measured. Replays that do
  not stop within the budget are counted separately.
- Control (uninformative channels): the same replays with the cheap features permuted across candidates (50
  permutations per universe, random start each). The rule should stop later or not at all, without more misses.
- Gate: at delta = 0.2 the mean realised misses do not exceed delta (the bootstrap interval reaches down to delta or
  below) in every universe with informative features.

Added after the first run (Dec 17, 13:50, logged in docs/14), when the gate failed:
- the value of the reported top k at the stop (0 = k median candidates, 1 = the true top k), to show whether the
  missed candidates matter, and the excess of the best missed candidate over the reported k-th value;
- a variant with 4 and 8 random audit candidates measured after the space-filling start, whose leave-one-out
  residuals widen the predictive sds (``planner.run_policy(audit=...)``), informative features only. Every audit
  setting is reported; none is chosen afterwards.

Writes results/stopping_calibration.json and results/stopping_calibration_runs.csv.gz. Needs the challenge
package (data/challenge) and the DKL-BEPS file (data/public). About fifteen minutes with eight processes.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import warnings
from functools import cache
from multiprocessing import Pool

import numpy as np
import pandas as pd

from clear_microscopy import planner, queries, stats
from clear_microscopy.data import RESULTS
from clear_microscopy.public_data import beps_universe

DELTAS = (0.05, 0.1, 0.2, 0.5)
SETTINGS = {  # universe: (k, budget)
    "brass": (5, None),
    "polymer": (5, None),
    "wire": (5, None),
    "beps": (25, 150),
}
BEPS_STARTS = range(100)
PERMUTATIONS = range(50)
AUDITS = (0, 4, 8)


@cache
def universe(name: str) -> queries.Universe:
    return beps_universe() if name == "beps" else queries.REQUESTS[name]()


def _shuffled(base: queries.Universe, seed: int) -> queries.Universe:
    """The same universe with the cheap features permuted across candidates (positions and truth unchanged)."""
    candidates = base.candidates.copy()
    rows = np.random.default_rng(seed).permutation(len(candidates))
    candidates[base.feature_cols] = candidates[base.feature_cols].to_numpy()[rows]
    return dataclasses.replace(base, tiles=candidates)


def replay(job: tuple) -> list[dict]:
    """One replay; one row per delta."""
    warnings.filterwarnings("ignore")
    name, condition, start, seed, audit = job
    k, budget = SETTINGS[name]
    u = universe(name) if condition == "informative" else _shuffled(universe(name), seed)
    out = planner.run_policy(u, "ours", k=k, seed=seed, budget=budget, start=start, trace=True, audit=audit)
    order = out["order"]
    truth = u.candidates.truth.to_numpy()
    top = set(np.argsort(-truth)[:k])
    minutes = np.cumsum(u.costs()[order]) / 60
    value = planner.value_curve(u, order, k)
    rows = []
    for delta in DELTAS:
        step = planner.stop_step(out["trace"], delta)
        measured = order[:step] if step else order
        missed = [t for t in top if t not in measured]
        kth = np.sort(truth[measured])[-k] if len(measured) >= k else np.nan
        rows.append(
            {
                "universe": name,
                "condition": condition,
                "audit": audit,
                "start": start,
                "seed": seed,
                "delta": delta,
                "stopped": step is not None,
                "stop_step": step,
                "misses": k - len(top & set(measured)) if step else np.nan,
                "minutes": float(minutes[step - 1]) if step else np.nan,
                "fraction_measured": step / len(u.candidates) if step else np.nan,
                "value": float(value[step - 1]) if step else np.nan,
                "best_missed_excess": float(truth[missed].max() / kth - 1) if step and missed else np.nan,
            }
        )
    return rows


def jobs() -> list[tuple]:
    out = []
    for name in SETTINGS:
        starts = BEPS_STARTS if name == "beps" else range(len(universe(name).candidates))
        out += [(name, "informative", int(s), int(s), audit) for s in starts for audit in AUDITS]
        rng = np.random.default_rng(1000)
        n = len(universe(name).candidates)
        out += [(name, "features permuted", int(rng.integers(n)), int(seed), 0) for seed in PERMUTATIONS]
    return out


def summarise(runs: pd.DataFrame) -> list[dict]:
    rows = []
    for (name, condition, audit, delta), group in runs.groupby(["universe", "condition", "audit", "delta"], sort=False):
        stopped = group[group.stopped]
        misses = stopped.misses.to_numpy(float)
        any_miss = int((misses > 0).sum())
        rows.append(
            {
                "universe": name,
                "condition": condition,
                "audit": int(audit),
                "delta": delta,
                "k": SETTINGS[name][0],
                "replays": len(group),
                "stopped": len(stopped),
                "mean_misses": float(misses.mean()) if len(misses) else np.nan,
                "mean_misses_ci95": list(stats.bootstrap_mean_interval(misses)),
                "p_any_miss": any_miss / len(misses) if len(misses) else np.nan,
                "p_any_miss_ci95": list(stats.wilson_interval(any_miss, len(misses))),
                "minutes_median": float(stopped.minutes.median()) if len(stopped) else np.nan,
                "fraction_measured_median": float(stopped.fraction_measured.median()) if len(stopped) else np.nan,
                "value_median": float(stopped.value.median()) if len(stopped) else np.nan,
                "value_min": float(stopped.value.min()) if len(stopped) else np.nan,
                "best_missed_excess_median": float(stopped.best_missed_excess.median()) if len(stopped) else np.nan,
                "calibrated": bool(len(misses) and stats.bootstrap_mean_interval(misses)[0] <= delta),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()
    with Pool(args.processes) as pool:
        runs = pd.DataFrame([row for rows in pool.map(replay, jobs(), chunksize=4) for row in rows])
    runs.to_csv(RESULTS / "stopping_calibration_runs.csv.gz", index=False)
    summary = summarise(runs)
    out = {
        "protocol": __doc__.split("Protocol")[1].split("Writes")[0].strip(),
        "deltas": list(DELTAS),
        "skill_min": planner.SKILL_MIN,
        "audits": list(AUDITS),
        "summary": summary,
    }
    (RESULTS / "stopping_calibration.json").write_text(json.dumps(out, indent=1, default=float))
    table = pd.DataFrame(summary)
    columns = ["universe", "condition", "audit", "delta", "stopped", "mean_misses", "value_median", "minutes_median"]
    print(table[columns].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
