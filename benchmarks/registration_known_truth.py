"""Registration against known offsets: are the recovered offsets right, and do their uncertainties cover the truth?

Protocol (fixed before the first run, Dec 17, 2026):
- Pairs: every registered channel pair of the three samples except the wire's mislabelled 60 um AFM scan, whose
  content does not match its stated field (9 pairs).
- Known truth: the moving channel's stage coordinates are shifted by a random offset d, drawn uniformly in a disc of
  radius 0.6 times the pair's search range. This is exactly the kind of error registration corrects, and it needs no
  resampling, so d is known exactly. 12 offsets per pair (seed 0), each at three noise levels: as recorded, and with
  Gaussian noise of 0.5 and 1.0 times the moving image's standard deviation added (seed per draw).
- Expected result: the offset registered on the unshifted, noise-free pair plus d.
- Metrics: offset error |estimate - expected| (um); coverage of the reported 68% and 95% regions (Mahalanobis distance
  under the reported covariance against the chi-square quantiles with 2 degrees of freedom, 2.28 and 5.99).
- Baseline: the raw peak of the same masked cross-correlation on the same coarse canvas, without the posterior,
  sub-pixel refinement or block spread.
- Gate: coverage of the 95% region within 0.90-0.99, and median error at most the baseline's, at every noise level.

Writes results/registration_known_truth.json and results/registration_known_truth_runs.csv.gz. Needs the challenge
package. About ten minutes with eight processes.
"""

from __future__ import annotations

import argparse
import json
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

from clear_microscopy import align, stats
from clear_microscopy.data import RESULTS, resample

N_OFFSETS = 12
NOISE_LEVELS = (0.0, 0.5, 1.0)
RADIUS_FRACTION = 0.6
CHI2_2DOF = {0.68: 2.279, 0.95: 5.991}
EXCLUDED = ("wire: 'AFM 60 um' (as labelled) -> SE 60 um",)


def pairs() -> list[tuple[str, int]]:
    return [
        (sample, i)
        for sample, group in align.PAIRS.items()
        for i, pair in enumerate(group)
        if pair.name not in EXCLUDED
    ]


def _shifted(extent, d):
    x0, x1, y0, y1 = extent
    return (x0 + d[0], x1 + d[0], y0 + d[1], y1 + d[1])


def _register(pair, fixed, fixed_extent, moving, moving_extent) -> dict:
    return align.register(
        fixed,
        fixed_extent,
        moving,
        moving_extent,
        search_um=pair.search_um,
        coarse_px_um=pair.coarse_px_um,
        fine_px_um=pair.fine_px_um,
        prep_fixed=pair.prep_fixed,
        prep_moving=pair.prep_moving,
        fit_similarity=False,
    )


def raw_peak(pair, fixed, fixed_extent, moving, moving_extent) -> tuple[float, float]:
    """The baseline: the highest masked cross-correlation on the coarse canvas, with enough overlap."""
    canvas, shape = align._canvas(fixed_extent, pair.search_um, pair.coarse_px_um)
    f, f_mask = pair.prep_fixed.apply(resample(fixed, fixed_extent, canvas, shape), pair.coarse_px_um)
    g, g_mask = pair.prep_moving.apply(resample(moving, moving_extent, canvas, shape), pair.coarse_px_um)
    f_mask &= np.isfinite(f)
    g_mask &= np.isfinite(g)
    max_shift = int(np.ceil(pair.search_um / pair.coarse_px_um))
    ncc, overlap, uy, ux = align.masked_ncc(f, f_mask, g, g_mask, max_shift)
    ncc = np.where(overlap >= 0.25 * min(f_mask.sum(), g_mask.sum()), ncc, np.nan)
    i, j = np.unravel_index(np.nanargmax(ncc), ncc.shape)
    return float(-ux[j] * pair.coarse_px_um), float(-uy[i] * pair.coarse_px_um)


def references(job: tuple[str, int]) -> tuple:
    """Offsets of the unshifted, noise-free pair: ours and the baseline's."""
    warnings.filterwarnings("ignore")
    sample, index = job
    pair = align.PAIRS[sample][index]
    fixed, fixed_extent = pair.fixed.load(sample)
    moving, moving_extent = pair.moving.load(sample)
    ours = _register(pair, fixed, fixed_extent, np.asarray(moving, float), moving_extent)["offset_um"]
    return job, np.asarray(ours), np.asarray(raw_peak(pair, fixed, fixed_extent, moving, moving_extent))


def offsets(search_um: float) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    out = []
    for _ in range(N_OFFSETS):
        radius = RADIUS_FRACTION * search_um * np.sqrt(rng.random())
        angle = rng.uniform(0, 2 * np.pi)
        out.append(np.array([radius * np.cos(angle), radius * np.sin(angle)]))
    return out


def evaluate_draw(job: tuple) -> list[dict]:
    """One known offset of one pair at every noise level."""
    warnings.filterwarnings("ignore")
    sample, index, draw, reference, baseline_reference = job
    pair = align.PAIRS[sample][index]
    fixed, fixed_extent = pair.fixed.load(sample)
    moving, moving_extent = pair.moving.load(sample)
    moving = np.asarray(moving, dtype=float)
    scale = float(np.nanstd(moving))
    d = offsets(pair.search_um)[draw]
    rows = []
    for noise in NOISE_LEVELS:
        noisy = moving
        if noise:
            noisy = moving + np.random.default_rng(1000 * draw + int(10 * noise)).normal(0, noise * scale, moving.shape)
        extent = _shifted(moving_extent, d)
        row = {"sample": sample, "pair": pair.name, "draw": draw, "noise": noise, "dx_um": d[0], "dy_um": d[1]}
        try:
            result = _register(pair, fixed, fixed_extent, noisy, extent)
        except ValueError as error:  # too little overlap at this offset: counted, not dropped
            rows.append(row | {"failed": str(error)})
            continue
        expected = reference + d
        residual = np.asarray(result["offset_um"]) - expected
        covariance = np.asarray(result["cov_um2"])
        mahalanobis = float(residual @ np.linalg.solve(covariance, residual))
        baseline = np.asarray(raw_peak(pair, fixed, fixed_extent, noisy, extent)) - (baseline_reference + d)
        rows.append(
            row
            | {
                "failed": "",
                "error_um": float(np.hypot(*residual)),
                "sigma_um": float(np.hypot(*result["sigma_um"])),
                "within_68": mahalanobis <= CHI2_2DOF[0.68],
                "within_95": mahalanobis <= CHI2_2DOF[0.95],
                "baseline_error_um": float(np.hypot(*baseline)),
                "trust": result["trust"],
            }
        )
    return rows


def summarise(runs: pd.DataFrame) -> list[dict]:
    out = []
    for (pair, noise), group in runs.groupby(["pair", "noise"], sort=False):
        ok = group[group.failed == ""]
        n68, n95 = int(ok.within_68.sum()), int(ok.within_95.sum())
        out.append(
            {
                "pair": pair,
                "noise": noise,
                "draws": len(group),
                "failed": int((group.failed != "").sum()),
                "median_error_um": float(ok.error_um.median()),
                "p90_error_um": float(ok.error_um.quantile(0.9)),
                "median_sigma_um": float(ok.sigma_um.median()),
                "coverage_68": n68 / len(ok),
                "coverage_68_ci95": list(stats.wilson_interval(n68, len(ok))),
                "coverage_95": n95 / len(ok),
                "coverage_95_ci95": list(stats.wilson_interval(n95, len(ok))),
                "baseline_median_error_um": float(ok.baseline_error_um.median()),
            }
        )
    for noise, group in runs.groupby("noise"):
        ok = group[group.failed == ""]
        n95 = int(ok.within_95.sum())
        out.append(
            {
                "pair": "all pairs",
                "noise": noise,
                "draws": len(group),
                "failed": int((group.failed != "").sum()),
                "median_error_um": float(ok.error_um.median()),
                "coverage_68": float(ok.within_68.mean()),
                "coverage_95": n95 / len(ok),
                "coverage_95_ci95": list(stats.wilson_interval(n95, len(ok))),
                "baseline_median_error_um": float(ok.baseline_error_um.median()),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()
    with Pool(args.processes) as pool:
        refs = pool.map(references, pairs())
        jobs = [(s, i, draw, ours, base) for (s, i), ours, base in refs for draw in range(N_OFFSETS)]
        runs = pd.DataFrame([row for rows in pool.map(evaluate_draw, jobs) for row in rows])
    runs.to_csv(RESULTS / "registration_known_truth_runs.csv.gz", index=False)
    summary = summarise(runs)
    out = {"protocol": __doc__.split("Protocol")[1].split("Writes")[0].strip(), "summary": summary}
    (RESULTS / "registration_known_truth.json").write_text(json.dumps(out, indent=1, default=float))
    table = pd.DataFrame(summary)
    columns = ["pair", "noise", "failed", "median_error_um", "coverage_68", "coverage_95", "baseline_median_error_um"]
    print(table[columns].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
