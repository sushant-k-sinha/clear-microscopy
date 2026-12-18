"""BSD height on many random held-out regions instead of four quadrants, and interval calibration at every level.

Protocol (fixed before the first run, Dec 17, 2026):
- Samples: brass and polymer (the wire package has no BSD quadrants).
- Folds: 40 random rectangles inside the AFM field (seeds 0-39), each covering 10-40% of the AFM pixels with an aspect
  ratio of 0.5-2. The model trains on the remaining AFM pixels outside a 6-pixel guard band and predicts the rectangle.
  The same code as Task 2 (``bsd.evaluate``) scores ours and the shape-from-shading baseline with a scale fitted
  on the same training AFM.
- Metrics per fold: shape r and RMSE after a plane fit, and absolute RMSE of the delivered map (nm). Paired differences
  (ours minus baseline) with percentile-bootstrap 95% intervals over folds and the share of folds where ours is better;
  error against the size of the held-out region.
- Calibration: leave-one-fold-out split-conformal coverage at nominal 50, 68, 80, 90, 95 and 99%, with errors binned
  by distance to the nearest training AFM pixel, with and without scaling by local relief. Random rectangles overlap,
  so the calibration folds share pixels (not models) with the held-out fold; this is stated with the result.

Writes results/geometry_random_folds.json. Needs the challenge package. About ten minutes with eight processes.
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

from clear_microscopy import bsd, stats, uncertainty
from clear_microscopy.data import RESULTS

SAMPLES = ("brass", "polymer")
N_FOLDS = 40
AREA_RANGE = (0.10, 0.40)
GUARD_PX = 6
LEVELS = (0.5, 0.68, 0.8, 0.9, 0.95, 0.99)


@cache
def stack_and_features(sample: str):
    stack = bsd.height_stack(sample)
    return stack, bsd.features(stack)


def random_fold(mask, seed: int):
    """A random rectangle covering 10-40% of the measured pixels, and the training pixels outside its guard band."""
    rng = np.random.default_rng(seed)
    rows, cols = np.where(mask)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    for _ in range(200):
        area = rng.uniform(*AREA_RANGE) * mask.sum()
        aspect = np.exp(rng.uniform(np.log(0.5), np.log(2.0)))
        h = int(min(r1 - r0, np.sqrt(area * aspect)))
        w = int(min(c1 - c0, area / max(h, 1)))
        top, left = rng.integers(r0, r1 - h + 1), rng.integers(c0, c1 - w + 1)
        test = np.zeros_like(mask)
        test[top : top + h, left : left + w] = True
        test &= mask
        if AREA_RANGE[0] * 0.8 <= test.sum() / mask.sum() <= AREA_RANGE[1] * 1.2:
            train = mask & ~ndimage.binary_dilation(test, iterations=GUARD_PX)
            return f"r{seed}", train, test
    raise ValueError(f"no valid rectangle for seed {seed}")


def evaluate_fold(job: tuple[str, int]):
    warnings.filterwarnings("ignore")
    sample, seed = job
    stack, f = stack_and_features(sample)
    mask = np.isfinite(stack.reference)
    fold = random_fold(mask, seed)
    rows, records = bsd.evaluate(stack, f, [fold])
    rows[0].update(sample=sample, test_fraction=float(fold[2].sum() / mask.sum()))
    return rows[0], records.assign(sample=sample)


def paired(rows: pd.DataFrame, ours: str, theirs: str, lower_is_better: bool) -> dict:
    difference = (rows[ours] - rows[theirs]).to_numpy()
    better = (difference < 0) if lower_is_better else (difference > 0)
    return {
        "mean_difference": float(difference.mean()),
        "ci95": list(stats.bootstrap_mean_interval(difference)),
        "ours_better_in": int(better.sum()),
        "folds": len(difference),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()
    jobs = [(sample, seed) for sample in SAMPLES for seed in range(N_FOLDS)]
    with Pool(args.processes) as pool:
        results = pool.map(evaluate_fold, jobs, chunksize=1)
    out = {"protocol": __doc__.split("Protocol")[1].split("Writes")[0].strip()}
    for sample in SAMPLES:
        rows = pd.DataFrame([r for r, _ in results if r["sample"] == sample])
        records = pd.concat([rec for r, rec in results if r["sample"] == sample], ignore_index=True)
        coverage = {}
        for scaled in (False, True):
            table = pd.DataFrame(uncertainty.coverage(records, levels=LEVELS, relief_scaled=scaled))
            summary = table.groupby("level").agg(coverage=("coverage", "mean"), halfwidth_nm=("halfwidth_nm", "mean"))
            coverage["distance and local relief" if scaled else "distance only"] = (
                summary.round(4).reset_index().to_dict("records")
            )
        size = np.corrcoef(rows.test_fraction, rows.fused_abs_rmse_nm)[0, 1]
        out[sample] = {
            "folds": rows.round(5).to_dict("records"),
            "median": rows.drop(columns=["fold", "sample"]).median().round(4).to_dict(),
            "absolute_rmse_ours_minus_baseline_nm": paired(rows, "fused_abs_rmse_nm", "sfs_abs_abs_rmse_nm", True),
            "shape_r_ours_minus_baseline": paired(rows, "stacked_shape_r", "sfs_abs_shape_r", False),
            "corr_error_vs_region_size": float(size),
            "coverage": coverage,
        }
        a, s = out[sample]["absolute_rmse_ours_minus_baseline_nm"], out[sample]["shape_r_ours_minus_baseline"]
        print(
            f"{sample}: absolute RMSE ours - baseline {a['mean_difference']:+.2f} nm {np.round(a['ci95'], 2)}, "
            f"better in {a['ours_better_in']}/{a['folds']}; shape r ours - baseline {s['mean_difference']:+.3f} "
            f"{np.round(s['ci95'], 3)}, better in {s['ours_better_in']}/{s['folds']}"
        )
        for key, values in coverage.items():
            print("   ", key, [(v["level"], v["coverage"]) for v in values])
    (RESULTS / "geometry_random_folds.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
