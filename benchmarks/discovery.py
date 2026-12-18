"""Anomaly discovery: can Claude diagnose real instrument artifacts in this data, and does it need tools to do so?

Six tasks from the recorded data: four real anomalies (the wire's "tantalum", which is a Si-escape peak of Sn L-alpha;
the polymer's slope constant 4x the brass value, which is a thin film on silicon; the polymer's "tin", a pile-up sum
peak; and silicon particles in the wire) and controls where the shipped label is right (titanium in the wire, chlorine
contamination). Each task was run five times per model with a blind toolbox (spectra, line database, detector
response, peak fitting, a Monte Carlo lookup) and five times from recall alone, plus two tool ablations.

The runs were recorded on Dec 16, 2026 with Claude Opus 5.5 and Sonnet 5.5 and are stored, scored, in
results/discovery_runs.json. This script recomputes every statistic from them and writes results/discovery.json.

Usage: python benchmarks/discovery.py
"""

from __future__ import annotations

import json
from math import comb

import numpy as np

from clear_microscopy import stats
from clear_microscopy.data import RESULTS


def _ci95(successes: int, n: int) -> list[float]:
    return [round(v, 3) for v in stats.wilson_interval(successes, n)]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for b and c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def rates(runs: list[dict]) -> dict:
    n = len(runs)
    correct = sum(bool(r["correct"]) for r in runs)
    mechanism = sum(bool(r["mechanism_ok"]) for r in runs)
    confident = [r for r in runs if r.get("confidence") is not None]
    brier = (
        np.mean([(float(r["confidence"]) - float(bool(r["correct"]))) ** 2 for r in confident]) if confident else np.nan
    )
    return {
        "runs": n,
        "correct": correct,
        "correct_rate": round(correct / n, 3) if n else None,
        "correct_ci95": _ci95(correct, n),
        "mechanism": mechanism,
        "mechanism_rate": round(mechanism / n, 3) if n else None,
        "brier_score": round(float(brier), 3),
    }


def main() -> None:
    runs = json.loads((RESULTS / "discovery_runs.json").read_text())
    main_runs = [r for r in runs if r["source"] in ("discovery_bench_eds", "discovery_bench_polymer_k")]
    models = sorted({r["model"] for r in runs})
    out = {"models": models, "by_model": {}, "by_task": {}, "ablations": {}}
    for model in models:
        mine = [r for r in main_runs if r["model"] == model]
        tools = {(r["task"], r["repeat"]): r for r in mine if r["condition"] == "tools"}
        recall = {(r["task"], r["repeat"]): r for r in mine if r["condition"] == "no_tools"}
        pairs = [(tools[k], recall[k]) for k in tools if k in recall]
        b = sum(bool(t["correct"]) and not bool(n["correct"]) for t, n in pairs)
        c = sum(bool(n["correct"]) and not bool(t["correct"]) for t, n in pairs)
        out["by_model"][model] = {
            "with_tools": rates(list(tools.values())),
            "recall_only": rates(list(recall.values())),
            "paired_tasks": len(pairs),
            "tools_better": b,
            "recall_better": c,
            "mcnemar_exact_p": mcnemar_exact(b, c),
        }
    for task in sorted({r["task"] for r in main_runs}):
        out["by_task"][task] = {
            condition: rates([r for r in main_runs if r["task"] == task and r["condition"] == condition])
            for condition in ("tools", "no_tools")
        }
    for condition in sorted({r["condition"] for r in runs if r["condition"].startswith("tools_minus")}):
        ablated = [r for r in runs if r["condition"] == condition]
        tasks = sorted({r["task"] for r in ablated})
        full = [r for r in main_runs if r["condition"] == "tools" and r["task"] in tasks]
        per_task = {
            task: {
                "ablated": rates([r for r in ablated if r["task"] == task]),
                "full_toolbox": rates([r for r in full if r["task"] == task]),
            }
            for task in tasks
        }
        out["ablations"][condition] = {
            "tasks": tasks,
            "ablated": rates(ablated),
            "full_toolbox": rates(full),
            "by_task": per_task,
        }
    (RESULTS / "discovery.json").write_text(json.dumps(out, indent=1))
    for model, row in out["by_model"].items():
        t, n = row["with_tools"], row["recall_only"]
        print(
            f"{model}: tools {t['correct']}/{t['runs']}, recall {n['correct']}/{n['runs']}, "
            f"McNemar p = {row['mcnemar_exact_p']:.2g}"
        )
    film = out["by_task"]["polymer_k"]
    print(
        f"polymer film: tools {film['tools']['correct']}/{film['tools']['runs']}, "
        f"recall {film['no_tools']['correct']}/{film['no_tools']['runs']}"
    )
    for condition, row in out["ablations"].items():
        for task, cell in row["by_task"].items():
            print(
                f"  {condition} / {task}: mechanism {cell['ablated']['mechanism_rate']} "
                f"vs {cell['full_toolbox']['mechanism_rate']}"
            )
        print(
            f"{condition}: mechanism {row['ablated']['mechanism_rate']} "
            f"vs full {row['full_toolbox']['mechanism_rate']} on {', '.join(row['tasks'])}"
        )


if __name__ == "__main__":
    main()
