"""The planner on a public autonomous-microscopy benchmark: band-excitation piezoresponse spectroscopy of PbTiO3.

Candidates are 2 x 2 pixel blocks of the 3 um BEPS grid; the cheap features are the four image channels (block mean
and local texture); the hidden value is the off-field hysteresis-loop area, revealed one candidate at a time. Each
policy has a budget of 150 measurements, and we report the fraction of the true top 25 found after 50, 100 and 150
(10 seeds). Data: the DKL-BEPS PbTiO3 set (Ziatdinov, Liu, Kalinin), ``data/public/dkl_beps_pto/PTO_BEPS_3um.npz``.
Writes results/beps.json.
"""

import argparse
import json
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

from clear_microscopy import planner
from clear_microscopy.data import RESULTS
from clear_microscopy.public_data import beps_universe

POLICIES = ("random", "greedy_proxy", "greedy_oracle_proxy", "spatial_gp", "ours")
K, BUDGET, BUDGETS, SEEDS = 25, 150, (50, 100, 150), range(10)


def job(seed):
    warnings.filterwarnings("ignore")
    universe = beps_universe()
    candidates = universe.candidates
    start = int(np.random.default_rng(10_000 + seed).integers(len(candidates)))
    rows = []
    for policy in POLICIES:
        order = planner.run_policy(universe, policy, k=K, seed=seed, budget=BUDGET, start=start)["order"]
        recall, value = planner.recall_curve(universe, order, K), planner.value_curve(universe, order, K)
        rows += [
            {"policy": policy, "seed": seed, "budget": b, "recall": float(recall[b - 1]), "value": float(value[b - 1])}
            for b in BUDGETS
        ]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()
    with Pool(args.processes) as pool:
        runs = pd.DataFrame([r for rows in pool.map(job, list(SEEDS)) for r in rows])
    n = len(beps_universe().candidates)
    summary = (
        runs.groupby(["policy", "budget"])
        .agg(recall_mean=("recall", "mean"), recall_sd=("recall", "std"), value_mean=("value", "mean"))
        .reset_index()
        .assign(fraction_measured=lambda d: d.budget / n)
    )
    out = {
        "candidates": n,
        "k": K,
        "seeds": list(SEEDS),
        "policies": POLICIES,
        "summary": summary.round(4).to_dict("records"),
        "runs": runs.round(4).to_dict("records"),
    }
    (RESULTS / "beps.json").write_text(json.dumps(out, indent=1, default=float))
    print(summary.pivot(index="policy", columns="budget", values="recall_mean").round(3).to_string())


if __name__ == "__main__":
    main()
