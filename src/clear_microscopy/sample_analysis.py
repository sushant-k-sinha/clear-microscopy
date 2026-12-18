"""Every step a described sample's channels allow, with the reason for each step that is skipped.

The steps are the same functions the three challenge samples use: registration with uncertainty
(:mod:`clear_microscopy.samples`), the contrast explanation (:func:`contrast.explain`), BSD height anchored to AFM
(:func:`bsd.evaluate`) and the measurement planner replayed on the detected features (:func:`planner.replay`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import bsd, contrast, planner, samples
from .data import downsample
from .queries import Universe

AFM_LINE_UM, AFM_LINE_HZ, AFM_OVERHEAD_S = 24.0 / 500, 0.5, 60.0  # default AFM line spacing, line rate, approach
PREVIEW_PX = 400  # longest side of the preview images saved for the app
FEATURE_COLUMNS = [
    "id",
    "polarity",
    "area_um2",
    "x_um",
    "y_um",
    "label",
    "p_label",
    "composition_share",
    "relief_share",
]


def channel_checks(stack, rows: list[dict]) -> list[dict]:
    """Coverage and dynamic range of every channel on the grid, and the trust of every registration."""
    out = []
    for group, channels in (
        ("electron", stack.electron),
        ("material", stack.material),
        ("height", {"height": stack.height_um}),
    ):
        for name, image in channels.items():
            finite = np.isfinite(image)
            values = image[finite]
            flat = bool(values.size == 0 or np.nanstd(values) == 0)
            out.append(
                {
                    "channel": name,
                    "group": group,
                    "covered_fraction": float(finite.mean()),
                    "flat": flat,
                    "saturated_fraction": float(np.mean((values == values.min()) | (values == values.max())))
                    if values.size and not flat
                    else 0.0,
                }
            )
    for row in rows:
        out.append(
            {"channel": row["pair"], "group": "registration", "trust": row["trust"], "sigma_um": row["sigma_um"]}
        )
    return out


def explain_step(stack, n_draws: int = 24, seed: int = 0) -> tuple[list[dict], pd.DataFrame]:
    """The contrast explanation of every electron channel: summaries and the feature table."""
    summaries, tables = [], []
    for channel in stack.electron:
        result = contrast.explain(stack, channel, n_draws=n_draws, seed=seed)
        features = result["features"].assign(channel=channel)
        explained = features[features.label != "missing evidence"]
        summaries.append(
            {
                "channel": channel,
                "n_features": int(len(features)),
                "n_explained": int(len(explained)),
                "label_counts": {k: int(v) for k, v in features.label.value_counts().items()},
                "cv_r2": result["cv_r2"],
                "evidence_weights": result["evidence_weights"],
            }
        )
        tables.append(features.reindex(columns=["channel"] + FEATURE_COLUMNS))
    return summaries, pd.concat(tables, ignore_index=True)


def height_step(desc: dict, stack, rows: list[dict]) -> dict:
    """Held-out BSD height against AFM (leave-one-quadrant-out), ours and the baseline map."""
    inputs = samples.height_inputs(desc, stack, rows)
    f = bsd.features(inputs)
    folds = bsd.quadrant_folds(np.isfinite(inputs.reference), margin_px=6)
    fold_rows, _ = bsd.evaluate(inputs, f, folds)
    table = pd.DataFrame(fold_rows)
    return {
        "baseline": "supplied map" if "baseline_height" in desc else "quadrant-slope integration (nominal k)",
        "folds": fold_rows,
        "mean": {k: float(table[k].mean()) for k in table.columns if k != "fold"},
    }


def bsd_height_contrast(stack, f: pd.DataFrame) -> np.ndarray:
    """Per feature, BSD-only height (quadrant slopes integrated with the nominal k) inside minus a surrounding ring
    (nm), with the disc and ring of :func:`queries.compile_query`."""
    height = bsd.quadrant_slope_height(stack.quadrants, stack.pixel_um)
    rr, cc = np.ogrid[: stack.shape[0], : stack.shape[1]]
    out = []
    for r in f.itertuples():
        radius = max(1.0, np.sqrt(r.area_um2 / np.pi) / stack.pixel_um)
        d2 = (rr - r.row) ** 2 + (cc - r.col) ** 2
        disc, ring = d2 <= radius**2, (d2 > radius**2) & (d2 <= (radius + max(2.0, 0.6 / stack.pixel_um)) ** 2)
        out.append(float((np.nanmean(height[disc]) - np.nanmean(height[ring])) * 1e3))
    return np.array(out)


def feature_universe(desc: dict, stack, k: int) -> Universe:
    """Detected features of the grid channel as candidates: cheap channel contrasts as features, AFM height as truth."""
    channel = desc["grid"]["channel"]
    f = contrast.feature_table(stack, channel)
    cheap = [c for c in f.columns if c.endswith("(sd)")]
    tiles = f[["id", "x_um", "y_um", "area_um2", "peak_z"]].copy()
    tiles["i"], tiles["j"] = (f["row"] // 20).astype(int), f["col"].astype(int)
    tiles["sign"] = np.where(f["polarity"] == "bright", 1.0, -1.0)
    for c in cheap:
        tiles["c_" + c.replace(" (sd)", "").replace(" ", "_").replace("/", "_")] = f[c]
    if stack.quadrants:  # BSD-only height, the cheap survey of relief (quadrant slopes integrated, nominal k)
        tiles["bsd_height_contrast_nm"] = bsd_height_contrast(stack, f)
    features = [
        c for c in tiles.columns if c.startswith("c_") or c in ("area_um2", "peak_z", "sign", "bsd_height_contrast_nm")
    ]
    features = [c for c in features if tiles[c].notna().mean() > 0.9]
    tiles[features] = tiles[features].fillna(tiles[features].median())
    tiles["truth"] = f["height (nm)"]
    tiles["qualifies"] = tiles.truth.notna()
    afm = {**{"line_um": AFM_LINE_UM, "line_hz": AFM_LINE_HZ}, **desc.get("afm", {})}
    tiles["window_um"] = np.maximum(2.0, 2 * np.sqrt(tiles.area_um2) + 1.0)
    tiles["cost_s"] = np.ceil(tiles.window_um / afm["line_um"]) / afm["line_hz"] + AFM_OVERHEAD_S
    proxy = "bsd_height_contrast_nm" if "bsd_height_contrast_nm" in features else "c_" + channel.replace(" ", "_")
    return Universe(
        desc["name"],
        f"the {k} features of the {channel} image that stand highest",
        "AFM height above the surroundings (nm, feature minus ring)",
        tiles,
        features,
        proxy if proxy in features else "peak_z",
        float(tiles.window_um.median()),
        float(tiles.cost_s.median()),
        f"per feature: window = max(2 um, 2 sqrt(area) + 1 um); lines at {afm['line_hz']} Hz + {AFM_OVERHEAD_S:.0f} s",
        log_values=False,
    )


def recommend_step(desc: dict, stack) -> dict:
    """The planner replayed on the detected features against baselines (20 random starts)."""
    k = int(desc.get("request", {}).get("k", 5))
    universe = feature_universe(desc, stack, k)
    n = len(universe.candidates)
    if n < max(12, 3 * k):
        raise ValueError(f"only {n} features with AFM truth; at least {max(12, 3 * k)} are needed to score a top {k}")
    runs = planner.replay(universe, k=k, seeds=range(20), policies=("random", "greedy_proxy", "spatial_gp", "ours"))
    return {
        "request": universe.request,
        "candidates": n,
        "proxy": universe.proxy_col,
        "summary": planner.summarize(universe, runs, k).to_dict("records"),
    }


def preview(stack) -> dict:
    """Small float32 copies of the grid image, the first material map and the height, for display."""
    factor = max(1, int(np.ceil(max(stack.shape) / PREVIEW_PX)))
    images = {"electron: " + next(iter(stack.electron)): next(iter(stack.electron.values()))}
    if stack.material:
        name, image = next(iter(stack.material.items()))
        images["material: " + name] = image
    if np.isfinite(stack.height_um).any():
        images["height (um)"] = stack.height_um
    return {name: downsample(image, factor).astype(np.float32) for name, image in images.items()}


def analyse(desc: dict) -> tuple[dict, pd.DataFrame, dict]:
    """Run every step the channels allow.

    Returns the summary (registrations, checks, explanation, height, planner and the steps skipped with their
    reasons), the feature table and the preview images.
    """
    stack, rows = samples.build_stack(desc)
    summary = {"name": desc["name"], "title": desc.get("title", desc["name"]), "pixel_um": stack.pixel_um}
    summary["grid"] = {"channel": desc["grid"]["channel"], "shape": list(stack.shape), "extent_um": list(stack.extent)}
    summary["registrations"], summary["checks"], skipped = rows, channel_checks(stack, rows), {}
    has_height = bool(np.isfinite(stack.height_um).any())
    features = pd.DataFrame(columns=["channel"] + FEATURE_COLUMNS)
    if stack.material and has_height:
        summary["explain"], features = explain_step(stack)
    else:
        skipped["explain"] = "needs composition evidence (a material channel) and an AFM height channel"
    if stack.quadrants and has_height:
        summary["height"] = height_step(desc, stack, rows)
    else:
        skipped["height"] = "needs the four BSD quadrants and an AFM height channel"
    if has_height:
        try:
            summary["recommend"] = recommend_step(desc, stack)
        except ValueError as reason:  # too few features under the AFM to score a replay
            skipped["recommend"] = str(reason)
    else:
        skipped["recommend"] = "needs an AFM height channel to score the planner"
    summary["skipped"] = skipped
    return summary, features, preview(stack)
