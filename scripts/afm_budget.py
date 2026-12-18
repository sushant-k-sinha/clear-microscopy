"""How much AFM does metric BSD height need? Height error against the number and placement of AFM anchor tiles.

Protocol (fixed before the first run, Dec 17, 2026):
- Samples: brass and polymer.
- Anchors: 1, 2, 4 or 8 square AFM tiles of 4 um, placed either uniformly at random inside the AFM field or at the
  highest local relief of the shape-from-shading map supplied with the data (the BSD-only choice a user could make
  before any AFM): non-overlapping tiles drawn at random from the top quarter of positions by relief; 10 seeds each.
  (The first run drew from too few top-relief positions, which all lay around one feature, so only one tile fitted;
  fixed and rerun, logged in docs/14.)
- The model trains on the tiles only and predicts the rest of the AFM field outside a 6-pixel guard band, with the
  same code as Task 2 (``bsd.evaluate``). The shape-from-shading baseline with a scale fitted on the same tiles is
  scored alongside.
- Metrics: absolute RMSE (nm) of the delivered map and shape r, median and interquartile range over seeds, against
  AFM minutes (tile area times the brass and polymer line times of the recordings).

Writes results/afm_budget.json. Needs the challenge package. About fifteen minutes with eight processes.
"""

from __future__ import annotations

import argparse
import json
import warnings
from functools import cache
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import ndimage

from clear_microscopy import bsd, queries, uncertainty
from clear_microscopy.data import RESULTS

SAMPLES = ("brass", "polymer")
N_TILES = (1, 2, 4, 8)
PLACEMENTS = ("random", "relief")
SEEDS = range(10)
TILE_UM = 4.0
GUARD_PX = 6


@cache
def stack_and_features(sample: str):
    stack = bsd.height_stack(sample)
    return stack, bsd.features(stack)


def tile_minutes(sample: str) -> float:
    """AFM minutes for one 4 um tile: lines at the recording's line spacing and rate, plus approach and settle."""
    line_um, line_hz = queries.AFM_LINE[sample]
    return (TILE_UM / line_um / line_hz + queries.OVERHEAD_S) / 60


def tiles_fold(stack, n: int, placement: str, seed: int):
    mask = np.isfinite(stack.reference)
    side = int(round(TILE_UM / stack.pixel_um))
    inside = ndimage.binary_erosion(mask, structure=np.ones((side, side)))
    rows, cols = np.where(inside)
    rng = np.random.default_rng(seed)
    candidates = np.arange(len(rows))
    if placement == "relief":
        relief = uncertainty.local_relief(np.nan_to_num(stack.sfs_um), stack.pixel_um, sigma_um=TILE_UM / 2)
        candidates = np.argsort(-relief[rows, cols])[: len(rows) // 4]  # the top quarter, so n tiles can fit
    train = np.zeros_like(mask)
    chosen = 0
    for idx in rng.permutation(candidates):
        r, c = rows[idx], cols[idx]
        block = (slice(r - side // 2, r - side // 2 + side), slice(c - side // 2, c - side // 2 + side))
        if train[block].any():
            continue
        train[block] = True
        chosen += 1
        if chosen == n:
            break
    train &= mask
    test = mask & ~ndimage.binary_dilation(train, iterations=GUARD_PX)
    return f"{placement}-{n}-{seed}", train, test


def evaluate(job: tuple):
    warnings.filterwarnings("ignore")
    sample, n, placement, seed = job
    stack, f = stack_and_features(sample)
    fold = tiles_fold(stack, n, placement, seed)
    rows, _ = bsd.evaluate(stack, f, [fold])
    return rows[0] | {"sample": sample, "n_tiles": n, "placement": placement, "seed": seed,
                      "afm_minutes": n * tile_minutes(sample)}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()
    jobs = [(s, n, p, seed) for s in SAMPLES for n in N_TILES for p in PLACEMENTS for seed in SEEDS]
    with Pool(args.processes) as pool:
        runs = pd.DataFrame(pool.map(evaluate, jobs, chunksize=1))
    columns = ["fused_abs_rmse_nm", "sfs_abs_abs_rmse_nm", "stacked_shape_r", "sfs_abs_shape_r", "afm_minutes"]
    grouped = runs.groupby(["sample", "placement", "n_tiles"])[columns]
    summary = pd.concat(
        {"median": grouped.median(), "q25": grouped.quantile(0.25), "q75": grouped.quantile(0.75)}, axis=1
    ).round(3)
    summary.columns = [f"{column}_{stat}" for stat, column in summary.columns]
    out = {
        "protocol": __doc__.split("Protocol")[1].split("Writes")[0].strip(),
        "summary": summary.reset_index().to_dict("records"),
        "runs": runs.round(5).to_dict("records"),
    }
    (RESULTS / "afm_budget.json").write_text(json.dumps(out, indent=1, default=float))
    print(
        summary[
            ["fused_abs_rmse_nm_median", "sfs_abs_abs_rmse_nm_median", "stacked_shape_r_median", "afm_minutes_median"]
        ].to_string()
    )


if __name__ == "__main__":
    main()
