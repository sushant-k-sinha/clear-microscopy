"""The app's live steps: a measurement session replayed on recorded AFM, and the contrast and height models re-run
with the user's settings, all from the processed arrays and request tables shipped with the repository.

The three requests' candidate tables (cheap features and the recorded AFM value of every candidate) are written by
``scripts/export_requests.py`` from the challenge package, so a session replays without the raw data.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import ndimage

from . import bsd, contrast, stacks, uncertainty
from .data import RESULTS
from .queries import Universe

REQUESTS = RESULTS / "requests"
TILE_UM, GUARD_PX = 4.0, 6  # AFM tile side for the height-budget run, and the guard band around training tiles
_META = (
    "sample",
    "request",
    "target",
    "feature_cols",
    "proxy_col",
    "tile_um",
    "cost_s",
    "cost_note",
    "notes",
    "log_values",
    "goal",
    "threshold",
)


def save_request(universe: Universe, folder=REQUESTS) -> None:
    """Write a request's candidate table (CSV) and its settings (JSON) for replay."""
    folder.mkdir(parents=True, exist_ok=True)
    universe.tiles.to_csv(folder / f"{universe.sample}.csv", index=False, float_format="%.6g")
    meta = {key: getattr(universe, key) for key in _META}
    (folder / f"{universe.sample}.json").write_text(json.dumps(meta, indent=1, default=float) + "\n")


def load_request(sample: str, folder=REQUESTS) -> Universe:
    """A request saved by :func:`save_request`, ready for :func:`planner.recommend`."""
    meta = json.loads((folder / f"{sample}.json").read_text())
    return Universe(tiles=pd.read_csv(folder / f"{sample}.csv"), **meta)


def measure(universe: Universe, measured: dict, row: int) -> dict:
    """Replay one measurement: the recorded value of candidate ``row``, appended in measurement order."""
    return {**measured, int(row): float(universe.candidates.truth.iloc[int(row)])}


def true_top(universe: Universe, k: int) -> set:
    """Rows of the true top ``k`` candidates (known in a replay, never shown to the planner)."""
    return set(np.argsort(-universe.candidates.truth.to_numpy())[:k].tolist())


def explain_live(sample: str, channel: str, n_draws: int = 24, seed: int = 0, sigma_um: float = 0.25) -> dict:
    """The contrast explanation of one channel re-run on the processed arrays (no registration-posterior draws)."""
    stack = stacks.load_processed(sample)[0]
    return contrast.explain(stack, channel, n_draws=n_draws, seed=seed, sigma_um=sigma_um)


def height_inputs(sample: str) -> bsd.HeightStack | None:
    """Inputs of the BSD height model from the processed arrays (the AFM serves as trace and retrace)."""
    stack, extra = stacks.load_processed(sample)
    baseline = extra.get("shape-from-shading height (baseline)")
    if not stack.quadrants or baseline is None:
        return None
    se = next(value for name, value in stack.electron.items() if name.startswith("SE"))
    return bsd.HeightStack(
        sample, stack.pixel_um, stack.extent, stack.quadrants, se, stack.height_um, stack.height_um, baseline
    )


def anchor_tiles(inputs: bsd.HeightStack, n: int, placement: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``n`` non-overlapping AFM tiles placed at random or at the highest baseline relief (the top quarter of
    positions); returns the training mask and the held-out mask beyond a guard band."""
    mask = np.isfinite(inputs.reference)
    side = int(round(TILE_UM / inputs.pixel_um))
    inside = ndimage.binary_erosion(mask, structure=np.ones((side, side)))
    rows, cols = np.where(inside)
    candidates = np.arange(len(rows))
    if placement == "relief":
        relief = uncertainty.local_relief(np.nan_to_num(inputs.sfs_um), inputs.pixel_um, sigma_um=TILE_UM / 2)
        candidates = np.argsort(-relief[rows, cols])[: max(1, len(rows) // 4)]
    train = np.zeros_like(mask)
    chosen = 0
    for index in np.random.default_rng(seed).permutation(candidates):
        r, c = rows[index], cols[index]
        block = (slice(r - side // 2, r - side // 2 + side), slice(c - side // 2, c - side // 2 + side))
        if train[block].any():
            continue
        train[block] = True
        chosen += 1
        if chosen == n:
            break
    train &= mask
    return train, mask & ~ndimage.binary_dilation(train, iterations=GUARD_PX)


def anchor_run(sample: str, n: int, placement: str, seed: int = 0) -> dict | None:
    """BSD height anchored to ``n`` AFM tiles, scored on the rest of the AFM field, ours and the baseline map."""
    inputs = height_inputs(sample)
    if inputs is None:
        return None
    train, test = anchor_tiles(inputs, n, placement, seed)
    held = {}
    rows, _ = bsd.evaluate(inputs, bsd.features(inputs), [("tiles", train, test)], held_out=held)
    return {
        "metrics": rows[0],
        "train": train,
        "test": test,
        "reference": inputs.reference,
        "ours": held["fused"],
        "baseline": held["sfs_abs"],
        "pixel_um": inputs.pixel_um,
    }
