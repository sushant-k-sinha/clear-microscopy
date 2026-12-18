"""Surface geometry from the four BSD quadrants, and the physics behind it -> results/geometry.json.

Held-out agreement with AFM (leave-one-quadrant-out) for our stacked height and the shape-from-shading and
quadrant-slope baselines; conformal coverage; the slope constant k by wavelength band; k from a few AFM tiles; film
thickness from BSD brightness; soft-domain protrusion, BSD against AFM; the FIRE imaging load; backscatter yields.
About 3 minutes.
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy import ndimage

from clear_microscopy import bsd, physics, uncertainty
from clear_microscopy.data import RESULTS


def quadrant_slope_rows(stack, folds):
    """Quadrant-slope baseline height with the nominal k, and with k and offsets fitted on training AFM."""
    ref, px = stack.reference, stack.pixel_um
    z_nominal = bsd.quadrant_slope_height(stack.quadrants, px)
    sx, sy = bsd.slope_signals(stack.quadrants)
    smoothed = ndimage.gaussian_filter(np.where(np.isfinite(ref), ref, np.nanmean(ref)), 1)
    g_row, g_col = np.gradient(smoothed, px)
    rows = []
    for name, train, test in folds:
        inner = ndimage.binary_erosion(train, iterations=4)
        cx = np.linalg.lstsq(np.c_[sx[inner], np.ones(inner.sum())], g_col[inner], rcond=None)[0]
        cy = np.linalg.lstsq(np.c_[sy[inner], np.ones(inner.sum())], -g_row[inner], rcond=None)[0]
        z_calibrated = bsd.integrate(cx[0] * sx + cx[1], -(cy[0] * sy + cy[1]), px)
        absolute, _ = bsd.calibrate_sfs(z_calibrated, ref, train)
        rows.append(
            {
                "fold": name,
                "nominal_shape_r": bsd.shape_metrics(z_nominal, ref, test)["r"],
                "calibrated_shape_r": bsd.shape_metrics(z_calibrated, ref, test)["r"],
                "k_x_from_afm": -cx[0],
                "k_y_from_afm": -cy[0],
                "calibrated_abs_rmse_nm": bsd.absolute_metrics(absolute, ref, test)["rmse_nm"],
            }
        )
    return rows


def mean_of(rows, drop=("fold",)):
    return pd.DataFrame(rows).drop(columns=list(drop)).mean().round(4).to_dict()


def error_by_distance(records):
    r = records.copy()
    r["bin"] = pd.cut(r.d_um, uncertainty.DISTANCE_BINS_UM, right=False)
    grouped = r.groupby("bin", observed=True)
    return [
        {
            "distance_um": str(b),
            "n": int(len(g)),
            "anchored_rmse_nm": float(np.sqrt(np.mean(g.err_nm**2))),
            "sfs_rmse_nm": float(np.sqrt(np.mean(g.err_sfs_nm**2))),
        }
        for b, g in grouped
    ]


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    out = {
        "materials": physics.material_table(),
        "yield_contrast": {
            "alpha vs beta brass": physics.yield_contrast("alpha brass (Cu-30Zn)", "beta brass (Cu-45Zn)"),
            "polyethylene vs polystyrene": physics.yield_contrast("polyethylene (CH2)n", "polystyrene (C8H8)"),
        },
    }
    stacks = {s: bsd.height_stack(s) for s in ("brass", "polymer")}
    for sample, stack in stacks.items():
        print(f"{sample}: height model, held-out quadrants")
        f = bsd.features(stack)
        folds = bsd.quadrant_folds(np.isfinite(stack.reference), margin_px=6)
        rows, records = bsd.evaluate(stack, f, folds)
        coverage = {}
        for scaled in (False, True):
            table = pd.DataFrame(uncertainty.coverage(records, relief_scaled=scaled)).groupby("level")
            key = "distance and local relief" if scaled else "distance only"
            coverage[key] = table[["coverage", "halfwidth_nm"]].mean().round(4).reset_index().to_dict("records")
        novel = records.novelty > 1
        out[sample] = {
            "pixel_um": stack.pixel_um,
            "folds": rows,
            "mean": mean_of(rows),
            "quadrant_slope": {"folds": quadrant_slope_rows(stack, folds), "nominal_k": bsd.K_NOMINAL},
            "coverage": coverage,
            "error_by_distance": error_by_distance(records),
            "novel_pixels": {
                "fraction": float(novel.mean()),
                "median_abs_error_nm": float(records.err_nm[novel].abs().median()),
                "median_abs_error_other_nm": float(records.err_nm[~novel].abs().median()),
            },
        }
        out[sample]["quadrant_slope"]["mean"] = mean_of(out[sample]["quadrant_slope"]["folds"])
    print("k by band, k from AFM tiles, thickness, domains, FIRE load")
    k_rows = physics.k_by_band(stacks["brass"]) + physics.k_by_band(stacks["polymer"])
    k_table = pd.DataFrame(k_rows)
    out["k_by_band"] = {
        "rows": k_rows,
        "summary_r_above_0.8": k_table[k_table.r > 0.8]
        .groupby("sample")
        .k.agg(["median", "min", "max", "count"])
        .round(4)
        .to_dict("index"),
    }
    calibration = pd.DataFrame(physics.k_calibration(stacks["brass"]) + physics.k_calibration(stacks["polymer"]))
    calibration["excess_rmse"] = calibration.rmse_calibrated_nm / calibration.rmse_all_afm_k_nm - 1
    summary = calibration.groupby(["sample", "placement", "n_tiles"]).median(numeric_only=True).drop(columns="rep")
    out["k_from_tiles"] = summary.round(4).reset_index().to_dict("records")
    mc = physics.monte_carlo_thin_film()
    beta_mc = -mc["darkening_per_100nm"]["predicted_at_inferred_thickness"] / 100.0
    out["thickness"] = {}
    for label, beta in (("Monte Carlo darkening rate, no AFM", beta_mc), ("one scale fitted on training AFM", None)):
        t = physics.thickness_map(stacks["polymer"], beta)
        out["thickness"][label] = {**mean_of(t["folds"]), "beta_per_nm": t["beta_per_nm"]}
    rows, summary = physics.domain_protrusions(stacks["polymer"])
    out["domain_protrusion"] = {"summary": summary, "domains": rows}
    out["fire_load"] = physics.fire_load()
    out["monte_carlo_thin_film"] = {
        k: mc[k]
        for k in ("peak_thickness_nm", "peak_k_ratio", "consistent_thickness_nm", "measured_k_ratio_polymer_over_brass")
    }
    (RESULTS / "geometry.json").write_text(json.dumps(out, indent=1, default=float))
    print(
        "brass shape r: stacked",
        out["brass"]["mean"]["stacked_shape_r"],
        "SFS",
        out["brass"]["mean"]["sfs_abs_shape_r"],
    )
    print(
        "polymer shape r: stacked",
        out["polymer"]["mean"]["stacked_shape_r"],
        "SFS",
        out["polymer"]["mean"]["sfs_abs_shape_r"],
    )
    print("wrote results/geometry.json")


if __name__ == "__main__":
    main()
