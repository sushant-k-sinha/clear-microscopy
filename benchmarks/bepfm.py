"""The planner on a second public dataset: band-excitation PFM of BiFeO3, a two-frequency survey against the full fit.

Protocol (fixed before the first run, Dec 17, 2026):
- Data: the BE-PFM BiFeO3 image of Zenodo record 3667000 (128 x 128 pixels, a 102-bin band-excitation response and
  a simple-harmonic-oscillator fit per pixel), read with h5py; candidates are 3 x 3 pixel blocks (1764).
- Cheap features: response amplitude and phase at two frequencies either side of the mean resonance, as a
  dual-frequency tracking scan would record, block-averaged with their local texture, and the amplitude ratio of the
  two frequencies. Hidden value: the fitted resonance frequency (local contact stiffness), revealed one candidate at a
  time.
- Goal: the true top 25. Policies as on DKL-BEPS: random, rank by one channel (the amplitude ratio), the best single
  channel in hindsight, a spatial GP without channel features, and ours. Budgets of 50, 100 and 150 measurements;
  10 seeds; recall of the true top 25 and the value of the reported top 25.

Writes results/bepfm.json. Data: data/public/bepfm_bfo_zenodo3667000 (see data/README.md). About three minutes.
"""

import argparse
import json
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

from clear_microscopy import planner
from clear_microscopy.data import RESULTS
from clear_microscopy.public_data import bepfm_universe

POLICIES = ("random", "greedy_proxy", "greedy_oracle_proxy", "spatial_gp", "ours")
K, BUDGET, BUDGETS, SEEDS = 25, 150, (50, 100, 150), range(10)


def job(seed):
    warnings.filterwarnings("ignore")
    universe = bepfm_universe()
    start = int(np.random.default_rng(10_000 + seed).integers(len(universe.candidates)))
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
    n = len(bepfm_universe().candidates)
    summary = (
        runs.groupby(["policy", "budget"])
        .agg(recall_mean=("recall", "mean"), recall_sd=("recall", "std"), value_mean=("value", "mean"))
        .reset_index()
        .assign(fraction_measured=lambda d: d.budget / n)
    )
    out = {
        "protocol": __doc__.split("Protocol")[1].split("Writes")[0].strip(),
        "candidates": n,
        "k": K,
        "seeds": list(SEEDS),
        "policies": POLICIES,
        "summary": summary.round(4).to_dict("records"),
        "runs": runs.round(4).to_dict("records"),
    }
    (RESULTS / "bepfm.json").write_text(json.dumps(out, indent=1, default=float))
    print(summary.pivot(index="policy", columns="budget", values="recall_mean").round(3).to_string())


if __name__ == "__main__":
    main()
