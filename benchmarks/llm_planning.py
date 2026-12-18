"""Should Claude choose the measurements, or orchestrate the planner that does? A test on DKL-BEPS PbTiO3.

Protocol (fixed before the first run, Dec 17, 2026):
- Universe and target as in benchmarks/beps.py: 2500 candidates (2 x 2 pixel blocks), eight cheap image features, the
  hidden hysteresis-loop area; the task is to find the true top 25.
- Every arm starts from the planner's four space-filling measurements (seeds 0-4, the starts of benchmarks/beps.py)
  and then measures 96 more in 12 rounds of 8, so every arm makes the same decisions at the same times.
- Arms:
  1. the planner alone, in the same rounds: refitted each round, it measures its 8 highest acquisition values;
  2. Claude alone: the table of every candidate's position and features, then each round the values measured so far;
  3. Claude with the planner: as arm 2, plus each round the planner's 24 best candidates with predicted value,
     68% interval and probability of beating the current 25th best, and the 8 it would measure.
  The sequential planner of benchmarks/beps.py (one candidate per step) is quoted for reference.
- Claude Opus 5.5 and Sonnet 5.5, adaptive thinking at high effort, frozen prompts, no tools. Each answer must list
  8 unmeasured candidate ids; invalid or repeated ids are replaced by random unmeasured candidates and counted.
- Metrics per seed: the fraction of the true top 25 found after 100 measurements and the value ratio (as in beps.py);
  invalid picks; the share of arm 3's picks taken from the planner's 8; tokens, list-price cost and wall time.
- Added after the first run, because the arms did not come out in the expected order: seeds 5-9 (same protocol),
  pooled with seeds 0-4 by --pool; the registered five-seed summary is kept alongside the ten-seed one.
- No gate. Arm 3 matching arm 1 and both beating arm 2 supports "the mathematics decides, the language model
  orchestrates"; any other ordering is reported as found.

Writes results/llm_planning.json and results/llm_planning_transcripts.json.gz. About $20 and 15 minutes.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import norm

from clear_microscopy import planner, stats
from clear_microscopy.agent.session import FALLBACK_MODELS, PRICES_PER_MTOK
from clear_microscopy.data import PROJECT, RESULTS
from clear_microscopy.public_data import beps_universe

K, N_START, ROUNDS, PICKS, SHOWN = 25, 4, 12, 8, 24
SEEDS = range(5)
MODELS = ("claude-opus-5-5", "claude-sonnet-5-5")
SCHEMA = {
    "type": "object",
    "properties": {"ids": {"type": "array", "items": {"type": "integer"}}, "note": {"type": "string"}},
    "required": ["ids", "note"],
    "additionalProperties": False,
}
SYSTEM = """You are planning measurements on a band-excitation piezoresponse spectroscopy (BEPS) map of a PbTiO3 film. \
The map is divided into 2500 candidate locations. For every candidate you have its position (x_um, y_um) and eight \
cheap features from images recorded beforehand: the block mean and local texture of the response amplitude, phase, \
resonance frequency and quality factor. Measuring a candidate reveals its hysteresis-loop area, which takes a full \
spectroscopy sweep.

Goal: find the 25 candidates with the largest loop area. The budget is 100 measurements in all; four have been made. \
In each round you choose 8 candidates to measure next, then you see their values. Choose ids that have not been \
measured. Reply with the ids and a one-sentence note on your reasoning."""
PLANNER_NOTE = """A Gaussian-process planner fitted to the measurements so far (a Bayesian linear model in the eight \
features plus a spatial term) ranks the unmeasured candidates. Its 24 best, by its acquisition value:"""


def candidate_table(universe) -> str:
    c = universe.candidates
    columns = ["id", "x_um", "y_um"] + list(universe.feature_cols)
    return c[columns].to_csv(index=False, float_format="%.4g")


def start_order(universe, seed: int) -> list[int]:
    c = universe.candidates
    first = int(np.random.default_rng(10_000 + seed).integers(len(c)))
    return [int(t) for t in planner._maximin(c[["x_um", "y_um"]].to_numpy(), first, N_START)]


class Planner:
    """The planner's posterior each round, as in planner.run_policy, with the scale fixed from the start."""

    def __init__(self, universe, order: list[int]):
        c = universe.candidates
        self.y, self.costs = c.truth.to_numpy(), universe.costs(c)
        self.gp = planner.TileGP(
            c[universe.feature_cols].to_numpy(float), c[["x_um", "y_um"]].to_numpy(), log=universe.use_log
        )
        z0 = self.gp.transform(self.y[order])
        self.scale = (z0.mean(), max(z0.std(), 0.25 if self.gp.log else 1e-3))

    def rank(self, order: list[int], beta: float = 2.0) -> pd.DataFrame:
        self.gp.fit(order, self.y[order], scale=self.scale)
        mu, sd = self.gp.predict()
        unseen = np.setdiff1d(np.arange(len(self.y)), order)
        if len(order) < K:
            p_beat = np.full(len(unseen), np.nan)
            score = mu[unseen] + beta * sd[unseen]
        else:
            tau = np.sort(self.gp.transform(self.y[order]))[-K]
            p_beat = norm.sf((tau - mu[unseen]) / sd[unseen])
            score = p_beat / self.costs[unseen] + 1e-12 * (mu[unseen] + beta * sd[unseen])
        back = np.exp if self.gp.log else (lambda v: v)
        table = pd.DataFrame(
            {
                "id": unseen,
                "predicted": back(mu[unseen]),
                "low_68": back(mu[unseen] - sd[unseen]),
                "high_68": back(mu[unseen] + sd[unseen]),
                "p_beat_25th": p_beat,
                "score": score,
            }
        )
        return table.sort_values("score", ascending=False)


def valid_picks(ids, order: list[int], n: int, rng) -> tuple[list[int], int]:
    """The first ``n`` valid new ids, topped up with random unmeasured candidates; also the number replaced."""
    seen, picks = set(order), []
    for i in ids:
        if isinstance(i, int) and 0 <= i < n and i not in seen:
            picks.append(i)
            seen.add(i)
        if len(picks) == PICKS:
            break
    invalid = PICKS - len(picks)
    rest = [int(t) for t in rng.permutation(n) if int(t) not in seen]
    return picks + rest[:invalid], invalid


def request(model: str, messages: list) -> dict:
    """Parameters of every planning request, so that the cached prefix is identical across calls."""
    fallback = (
        {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"} if model in FALLBACK_MODELS else {}
    )
    return {
        "model": model,
        "max_tokens": 16000,
        "system": SYSTEM,
        "messages": messages,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
        **fallback,
    }


USAGE_FIELDS = {
    "input": "input_tokens",
    "output": "output_tokens",
    "cache_read": "cache_read_input_tokens",
    "cache_write": "cache_creation_input_tokens",
}


def count(usage: dict, response) -> None:
    for key, field in USAGE_FIELDS.items():
        usage[key] = usage.get(key, 0) + (getattr(response.usage, field, 0) or 0)


def cost_usd(model: str, usage: dict) -> float:
    prices = PRICES_PER_MTOK[model]
    return sum(usage.get(key, 0) * p for key, p in zip(USAGE_FIELDS, prices, strict=True)) / 1e6


def run_claude(client, universe, table: str, arm: str, model: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    y = universe.candidates.truth.to_numpy()
    order = start_order(universe, seed)
    helper = Planner(universe, order) if arm == "claude_with_planner" else None
    usage = dict.fromkeys(("input", "output", "cache_read", "cache_write"), 0)
    messages, rounds, t0 = [], [], time.time()
    first = [{"type": "text", "text": "Candidate table (CSV):\n" + table, "cache_control": {"type": "ephemeral"}}]
    for r in range(ROUNDS):
        measured = "\n".join(f"{i}: {y[i]:.4g}" for i in order)
        text = f"Round {r + 1} of {ROUNDS}. Measured so far (id: loop area):\n{measured}\n"
        suggested = []
        if helper is not None:
            ranked = helper.rank(order).head(SHOWN)
            suggested = [int(i) for i in ranked.id.head(PICKS)]
            shown = ranked.drop(columns="score").to_csv(index=False, float_format="%.4g")
            text += f"\n{PLANNER_NOTE}\n{shown}\nThe planner would measure: {suggested}\n"
        text += f"\nChoose the next {PICKS} candidates to measure."
        messages.append({"role": "user", "content": (first if r == 0 else []) + [{"type": "text", "text": text}]})
        response = client.beta.messages.create(**request(model, messages))
        count(usage, response)
        messages.append({"role": "assistant", "content": response.content})
        answer = next((b.text for b in response.content if b.type == "text"), "")
        try:
            reply = json.loads(answer)
        except json.JSONDecodeError:
            reply = {"ids": [], "note": f"unparsable reply ({response.stop_reason})"}
        picks, invalid = valid_picks(reply.get("ids", []), order, len(y), rng)
        rounds.append(
            {
                "round": r + 1,
                "picks": picks,
                "invalid": invalid,
                "note": reply.get("note", ""),
                "from_planner": len(set(picks) & set(suggested)) if suggested else None,
            }
        )
        order += picks
    cost = cost_usd(model, usage)
    return {
        "arm": arm,
        "model": model,
        "seed": seed,
        "order": order,
        "rounds": rounds,
        "usage": usage,
        "cost_usd": cost,
        "seconds": time.time() - t0,
    }


def run_planner(universe, seed: int) -> dict:
    order = start_order(universe, seed)
    helper = Planner(universe, order)
    for _ in range(ROUNDS):
        order += [int(i) for i in helper.rank(order).id.head(PICKS)]
    return {
        "arm": "planner",
        "model": "none",
        "seed": seed,
        "order": order,
        "rounds": [],
        "cost_usd": 0.0,
        "seconds": 0.0,
    }


def score(universe, run: dict) -> dict:
    order = run["order"][: N_START + ROUNDS * PICKS]
    rounds = run["rounds"]
    from_planner = [r["from_planner"] for r in rounds if r.get("from_planner") is not None]
    return {
        "arm": run["arm"],
        "model": run["model"],
        "seed": run["seed"],
        "recall": float(planner.recall_curve(universe, order, K)[-1]),
        "value": float(planner.value_curve(universe, order, K)[-1]),
        "invalid_picks": int(sum(r["invalid"] for r in rounds)),
        "share_from_planner": float(np.sum(from_planner) / (PICKS * len(from_planner))) if from_planner else None,
        "cost_usd": run["cost_usd"],
        "seconds": run["seconds"],
    }


def summarise(rows: pd.DataFrame) -> list[dict]:
    """Per arm and model: mean recall with a bootstrap interval, value, invalid picks, cost and time."""
    summary = []
    for (arm, model), g in rows.groupby(["arm", "model"], sort=False):
        low, high = stats.bootstrap_mean_interval(g.recall.to_numpy())
        summary.append(
            {
                "arm": arm,
                "model": model,
                "runs": len(g),
                "recall_mean": g.recall.mean(),
                "recall_ci95": [low, high],
                "value_mean": g.value.mean(),
                "invalid_picks": int(g.invalid_picks.sum()),
                "share_from_planner": g.share_from_planner.mean() if g.share_from_planner.notna().any() else None,
                "cost_usd": g.cost_usd.sum(),
                "seconds_median": g.seconds.median(),
            }
        )
    return summary


def pool_files(names: list[str]) -> None:
    """Pool the runs of several result files into results/llm_planning.json, keeping the first file's summary."""
    parts = [json.loads((RESULTS / f"{name}.json").read_text()) for name in names]
    rows = pd.DataFrame([row for part in parts for row in part["runs"]])
    out = dict(parts[0], protocol=__doc__.split("Protocol")[1].split("Writes")[0].strip())
    out.update(
        summary_registered=parts[0]["summary"],
        summary=summarise(rows),
        runs=rows.to_dict("records"),
        errors=[e for part in parts for e in part["errors"]],
        warm_up_cost_usd=sum(part["warm_up_cost_usd"] for part in parts),
        cost_usd_total=sum(part["cost_usd_total"] for part in parts),
        pooled_from=names,
    )
    (RESULTS / "llm_planning.json").write_text(json.dumps(out, indent=1, default=float))
    print(pd.DataFrame(out["summary"]).round(3).to_string(index=False))


def main() -> None:
    import anthropic
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--name", default="llm_planning")
    parser.add_argument("--pool", nargs="+", help="pool these result files into llm_planning.json and stop")
    args = parser.parse_args()
    if args.pool:
        pool_files(args.pool)
        return
    warnings.filterwarnings("ignore")
    load_dotenv(PROJECT / ".env")
    client = anthropic.Anthropic(max_retries=8)
    universe = beps_universe()
    table = candidate_table(universe)
    warm_up_cost = 0.0
    for model in args.models:  # write the cached system prompt and table once per model before the parallel runs
        first = [{"type": "text", "text": "Candidate table (CSV):\n" + table, "cache_control": {"type": "ephemeral"}}]
        ready = [{"type": "text", "text": "Reply with no ids and the note 'ready'."}]
        warm = {}
        count(warm, client.beta.messages.create(**request(model, [{"role": "user", "content": first + ready}])))
        warm_up_cost += cost_usd(model, warm)
    jobs = [(arm, m, s) for arm in ("claude_alone", "claude_with_planner") for m in args.models for s in args.seeds]

    def safe(job):
        try:
            return run_claude(client, universe, table, *job)
        except Exception as exc:  # an API failure after retries is reported, not fatal to the other runs
            return {"arm": job[0], "model": job[1], "seed": job[2], "error": repr(exc)}

    with ThreadPoolExecutor(10) as pool:
        finished = list(pool.map(safe, jobs))
    errors = [r for r in finished if "error" in r]
    runs = [r for r in finished if "error" not in r]
    runs += [run_planner(universe, s) for s in args.seeds]
    rows = pd.DataFrame([score(universe, r) for r in runs])
    summary = summarise(rows)
    sequential = next(
        r
        for r in json.loads((RESULTS / "beps.json").read_text())["summary"]
        if r["policy"] == "ours" and r["budget"] == 100
    )
    out = {
        "protocol": __doc__.split("Protocol")[1].split("Writes")[0].strip(),
        "sequential_planner_recall_at_100": sequential["recall_mean"],
        "summary": summary,
        "runs": rows.to_dict("records"),
        "errors": errors,
        "warm_up_cost_usd": warm_up_cost,
        "cost_usd_total": float(rows.cost_usd.sum()) + warm_up_cost,
    }
    (RESULTS / f"{args.name}.json").write_text(json.dumps(out, indent=1, default=float))
    transcripts = [{k: r[k] for k in ("arm", "model", "seed", "rounds", "usage")} for r in runs if r["rounds"]]
    with gzip.open(RESULTS / f"{args.name}_transcripts.json.gz", "wt") as fh:
        json.dump(transcripts, fh, default=float)
    print(pd.DataFrame(summary).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
