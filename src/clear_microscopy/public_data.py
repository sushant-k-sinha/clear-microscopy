"""Planner universes built from public autonomous-microscopy datasets (see data/README.md for sources and licences)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

from .data import PROJECT
from .queries import Universe

BEPS_PTO = PROJECT / "data" / "public" / "dkl_beps_pto" / "PTO_BEPS_3um.npz"
BEPFM_BFO = PROJECT / "data" / "public" / "bepfm_bfo_zenodo3667000" / "BEPFM_image_0001_128x128.h5"


def beps_universe(block: int = 2, target: str = "Image_Off_Field_Loop_Area") -> Universe:
    """BEPS grid as a planner universe with uniform cost (one spectroscopy measurement per candidate)."""
    archive = np.load(BEPS_PTO, allow_pickle=False)
    channels = {
        k.replace("Image_", ""): np.asarray(archive[k], float)
        for k in ("Image_Amplitude", "Image_Phase", "Image_Frequency", "Image_Q_Factor")
    }
    y = np.asarray(archive[target], float)
    h, w = y.shape[0] // block, y.shape[1] // block

    def block_mean(a):
        return a[: h * block, : w * block].reshape(h, block, w, block).mean((1, 3))

    columns = {"i": np.repeat(np.arange(h), w), "j": np.tile(np.arange(w), h)}
    columns["x_um"], columns["y_um"] = columns["j"] * 3.0 / w, columns["i"] * 3.0 / h
    features = []
    for name, a in channels.items():
        local_sd = np.sqrt(np.clip(ndimage.uniform_filter(a * a, 3) - ndimage.uniform_filter(a, 3) ** 2, 0, None))
        columns[f"{name}_mean"], columns[f"{name}_texture"] = block_mean(a).ravel(), block_mean(local_sd).ravel()
        features += [f"{name}_mean", f"{name}_texture"]
    columns["truth"] = block_mean(y).ravel()
    table = pd.DataFrame(columns)
    table.insert(0, "id", np.arange(len(table)))
    table["qualifies"] = True
    return Universe(
        "beps",
        "find the locations with the largest hysteresis-loop area",
        f"{target} (a.u.)",
        table,
        features,
        "Amplitude_mean",
        3.0 / w,
        1.0,
        "one BEPS spectroscopy measurement per candidate",
        ["public DKL benchmark (PbTiO3)"],
        log_values=False,
    )


def bepfm_universe(block: int = 3, bins: tuple = (25, 76)) -> Universe:
    """BE-PFM image of BiFeO3 as a planner universe: a two-frequency survey against the full resonance fit.

    Each pixel holds a band-excitation response over 102 frequency bins and a simple-harmonic-oscillator fit. The cheap
    features are the response amplitude and phase at two frequencies on either side of the mean resonance (what a
    dual-frequency tracking scan records), block-averaged with their local texture; the hidden value is the fitted
    resonance frequency, which follows the local contact stiffness. Candidates are ``block`` x ``block`` pixel blocks.
    """
    import h5py

    with h5py.File(BEPFM_BFO, "r") as handle:
        channel = handle["Measurement_000/Channel_000"]
        raw = np.asarray(channel["Raw_Data"])
        positions = np.asarray(channel["Position_Indices"])
        fit = np.asarray(channel["Raw_Data-SHO_Fit_000/Guess"])
    n_side = int(positions.max()) + 1
    order = np.lexsort((positions[:, 0], positions[:, 1]))  # row-major by (y, x)

    def as_image(values):
        return np.asarray(values, float)[order].reshape(n_side, n_side)

    images = {}
    for k, b in enumerate(bins):
        images[f"amplitude_{k}"] = as_image(np.abs(raw[:, b]))
        images[f"phase_{k}"] = as_image(np.angle(raw[:, b]))
    truth = as_image(fit["Frequency [Hz]"][:, 0])
    h = w = n_side // block

    def block_mean(a):
        return a[: h * block, : w * block].reshape(h, block, w, block).mean((1, 3))

    columns = {"i": np.repeat(np.arange(h), w), "j": np.tile(np.arange(w), h)}
    columns["x_um"], columns["y_um"] = columns["j"] * 1.0, columns["i"] * 1.0  # grid units; the scan size is not stored
    features = []
    for name, a in images.items():
        local_sd = np.sqrt(np.clip(ndimage.uniform_filter(a * a, 3) - ndimage.uniform_filter(a, 3) ** 2, 0, None))
        columns[f"{name}_mean"], columns[f"{name}_texture"] = block_mean(a).ravel(), block_mean(local_sd).ravel()
        features += [f"{name}_mean", f"{name}_texture"]
    columns["amplitude_ratio"] = (block_mean(images["amplitude_1"]) / block_mean(images["amplitude_0"])).ravel()
    features.append("amplitude_ratio")
    columns["truth"] = block_mean(truth).ravel()
    table = pd.DataFrame(columns)
    table.insert(0, "id", np.arange(len(table)))
    table["qualifies"] = np.isfinite(table.truth)
    return Universe(
        "bepfm",
        "find the locations with the highest contact-resonance frequency",
        "SHO resonance frequency (Hz)",
        table,
        features,
        "amplitude_ratio",
        float(block),
        1.0,
        "one band-excitation spectrum per candidate",
        ["public BE-PFM benchmark (BiFeO3)"],
        log_values=False,
    )
