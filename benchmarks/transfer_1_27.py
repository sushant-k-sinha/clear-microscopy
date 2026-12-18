"""Transfer to challenge 1.27, "Trust the fill": distance-conditioned, self-calibrated uncertainty for inpainted pixels.

The task (KalininGroup 2026 ML for Microscopy, challenge 1.27): fill the missing pixels of real AFM, PFM, KPFM,
topography and STEM images under six mask types, and give a per-pixel standard deviation that can be trusted. The
ground truth stays on the organisers' scoring server; only the predictions at missing pixels are sent.

What carries over from CLEAR is the Anchor step's uncertainty model: the error grows with distance from the nearest
measured pixel and with local texture, and the error model is calibrated split-conformally, here on the image's own
observed pixels so that no ground truth is needed.
1. Pseudo-masks hide observed pixels with the same geometry as the real mask (shifted copies of it; for a scan cut off
   early, the last observed rows before the cut). They are filled, and |error| is recorded against the distance to the
   nearest observed pixel and the local texture.
2. The standard deviation of a missing pixel is the RMS pseudo-error in its (distance, texture) bin, times one conformal
   factor chosen so that 90% of pseudo-pixels satisfy |error| <= 1.645 sd.
3. The same pseudo-errors choose the fill per image: biharmonic, periodic (Gerchberg-Papoulis) or, for a cut-off scan,
   mirrored. The fills are classical; the contribution is the mask-aware, self-calibrated uncertainty.

Baselines: the organisers' mean fill (their format example) and a biharmonic fill with one global standard deviation.
Protocol as in the research version (Dec 16, 2026); the method code is unchanged apart from naming.

Setup: copy scoring_client.py from the challenge folder into data/public/transfer_1_27/, make a virtual environment
there with numpy, scipy, scikit-image and gradio_client, and run this script with that environment's python. Masked
images are downloaded by the client into data/public/transfer_1_27/data/. Writes results/transfer_1_27.json. About
ten minutes, depending on the scoring server.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
WORK = REPO / "data" / "public" / "transfer_1_27"
DATASETS = ("afm_height", "pfm_amplitude", "topography", "kpfm", "stem")


def fill_biharmonic(image, mask):
    """Biharmonic inpainting on the robustly rescaled image."""
    from skimage.restoration import inpaint_biharmonic

    filled = np.where(mask, np.nanmean(image[~mask]), image)
    low, high = np.nanpercentile(image[~mask], [0.5, 99.5])
    z = (filled - low) / max(high - low, 1e-12)
    return inpaint_biharmonic(z, mask) * (high - low) + low


def fill_periodic(image, mask, iterations: int = 60, keep: float = 0.02):
    """Gerchberg-Papoulis: keep the strongest Fourier components of the estimate and re-impose the observed pixels."""
    estimate = fill_biharmonic(image, mask)
    for _ in range(iterations):
        spectrum = np.fft.fft2(estimate - estimate.mean())
        magnitude = np.abs(spectrum)
        spectrum[magnitude < np.quantile(magnitude, 1 - keep)] = 0
        estimate = np.where(mask, np.real(np.fft.ifft2(spectrum)) + estimate.mean(), image)
    return estimate


def cutoff_axis(mask):
    """('rows' or 'cols', index of the first missing line, direction) for a scan that stopped early, else None."""
    for name, profile in (("rows", mask.mean(1)), ("cols", mask.mean(0))):
        full = profile > 0.99
        if full.sum() >= 3:
            index = np.where(full)[0]
            if index.max() == len(profile) - 1:
                return name, int(index.min()), +1
            if index.min() == 0:
                return name, int(index.max()), -1
    return None


def fill_mirror(image, mask):
    """A scan that stopped early: reflect the measured scan across the cut, blended toward the column mean."""
    axis = cutoff_axis(mask)
    if axis is None:
        return fill_biharmonic(image, mask)
    name, i0, direction = axis
    a, m = (image, mask) if name == "rows" else (image.T, mask.T)
    out = a.copy()
    observed_rows = np.where(~m.all(1))[0]
    column_mean = np.nanmean(np.where(m, np.nan, a), 0)
    for k in range(a.shape[0]):
        if not m[k].all():
            continue
        distance = (k - i0 + 1) if direction > 0 else (i0 - k + 1)
        source = (i0 - distance) if direction > 0 else (i0 + distance)
        source = int(np.clip(source, observed_rows.min(), observed_rows.max()))
        weight = np.exp(-distance / 40.0)
        out[k] = weight * np.nan_to_num(a[source], nan=0.0) + (1 - weight) * column_mean
    out = np.where(m, out, a)
    if (~np.isfinite(out)).any():
        out = np.where(np.isfinite(out), out, np.nanmean(a))
    return out if name == "rows" else out.T


FILLS = {"biharmonic": fill_biharmonic, "periodic": fill_periodic, "mirror": fill_mirror}


def distance_and_texture(filled, mask):
    """Distance to the nearest observed pixel and local gradient texture (9-pixel mean of the smoothed gradient)."""
    distance = ndimage.distance_transform_edt(mask)
    gradient = np.hypot(*np.gradient(ndimage.gaussian_filter(filled, 1.0)))
    return distance, ndimage.uniform_filter(gradient, 9)


def pseudo_masks(mask, kind: str, rng, n: int = 3) -> list:
    """Masks over observed pixels with the geometry of the real mask, where the true values are known."""
    observed = ~mask
    h, w = mask.shape
    out = []
    if kind == "cutoff" and (axis := cutoff_axis(mask)) is not None:
        name, i0, direction = axis
        depth = (h - i0) if direction > 0 else i0 + 1
        for fraction in (0.5, 0.75, 1.0)[:n]:
            k = max(4, int(depth * fraction * 0.5))
            size = h if name == "rows" else w
            span = slice(max(0, i0 - k), i0) if direction > 0 else slice(i0 + 1, min(size, i0 + 1 + k))
            pseudo = np.zeros_like(mask)
            if name == "rows":
                pseudo[span, :] = True
            else:
                pseudo[:, span] = True
            out.append(pseudo & observed)
        return out
    for _ in range(n):
        dy, dx = rng.integers(h // 8, h - h // 8), rng.integers(w // 8, w - w // 8)
        pseudo = np.roll(np.roll(mask, dy, 0), dx, 1) & observed
        if kind == "scan_lines":  # keep the line geometry: shift along the slow axis only
            pseudo = np.roll(mask, rng.integers(1, h - 1), 0) & observed
        out.append(pseudo)
    return out


def predict(masked, mask, kind: str, seed: int = 0, n_pseudo: int = 3, n_distance: int = 6, n_texture: int = 3):
    """Filled image, calibrated standard deviation and fit details for one image (``masked`` is NaN where missing)."""
    rng = np.random.default_rng(seed)
    image = np.where(mask, np.nan, masked)
    methods = ("mirror", "biharmonic") if kind == "cutoff" else ("biharmonic", "periodic")
    pseudos = [p for p in pseudo_masks(mask, kind, rng, n_pseudo) if p.sum() > 20]
    records = {m: [] for m in methods}
    for method in methods:
        for pseudo in pseudos:
            combined = mask | pseudo
            filled = FILLS[method](np.where(combined, np.nan, image), combined)
            distance, texture = distance_and_texture(filled, combined)
            records[method].append((np.abs(filled - image)[pseudo], distance[pseudo], texture[pseudo]))
    rmse = {
        m: np.sqrt(np.mean(np.concatenate([r[0] for r in records[m]]) ** 2)) if records[m] else np.inf for m in methods
    }
    best = min(rmse, key=rmse.get)
    mean = FILLS[best](image, mask)
    if not records[best]:
        return mean, np.full(mask.shape, np.nanstd(image[~mask])), {"method": best, "scale": 1.0}
    errors, distance, texture = (np.concatenate([r[i] for r in records[best]]) for i in range(3))
    distance_edges = np.unique(np.quantile(distance, np.linspace(0, 1, n_distance + 1)))
    texture_edges = np.unique(np.quantile(texture, np.linspace(0, 1, n_texture + 1)))
    shape = (max(len(distance_edges) - 1, 1), max(len(texture_edges) - 1, 1))

    def bins(d, t):
        i = np.clip(np.searchsorted(distance_edges, d, side="right") - 1, 0, shape[0] - 1)
        j = np.clip(np.searchsorted(texture_edges, t, side="right") - 1, 0, shape[1] - 1)
        return i, j

    i, j = bins(distance, texture)
    table = np.full(shape, np.sqrt(np.mean(errors**2)))
    for a in range(shape[0]):
        for b in range(shape[1]):
            if ((i == a) & (j == b)).sum() >= 15:
                table[a, b] = np.sqrt(np.mean(errors[(i == a) & (j == b)] ** 2))
    scale = float(np.quantile(errors / np.maximum(table[i, j], 1e-12), 0.90)) / 1.645
    all_distance, all_texture = distance_and_texture(mean, mask)
    sd = np.where(mask, table[bins(all_distance, all_texture)] * scale, 0.0)
    floor = 1e-3 * (np.nanpercentile(image[~mask], 99) - np.nanpercentile(image[~mask], 1))
    return mean, np.maximum(sd, floor), {"method": best, "scale": scale, "pseudo_rmse": rmse[best]}


def baseline_mean_fill(masked, mask):
    visible = masked[~mask]
    return np.where(mask, visible.mean(), masked), np.full(mask.shape, visible.std())


def baseline_biharmonic_global(masked, mask):
    """Classical fill and one global standard deviation (the visible pixels' high-frequency residual)."""
    image = np.where(mask, np.nan, masked)
    residual = image - ndimage.gaussian_filter(np.where(mask, np.nanmean(image), image), 2)
    return fill_biharmonic(image, mask), np.full(mask.shape, float(np.nanstd(residual[~mask])))


METHODS = {
    "mean fill (organisers' example)": lambda s, kind: baseline_mean_fill(s["masked"], s["mask"].astype(bool)),
    "biharmonic + global std": lambda s, kind: baseline_biharmonic_global(s["masked"], s["mask"].astype(bool)),
    "ours: self-calibrated": lambda s, kind: predict(s["masked"], s["mask"].astype(bool), kind)[:2],
}


def main() -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.chdir(WORK)
    sys.path.insert(0, str(WORK))
    import scoring_client as client

    client._show_png = lambda *args, **kwargs: None  # the client would open plot windows outside a notebook
    out = {}
    for dataset in DATASETS:
        data, manifest = client.get_data(dataset)
        out[dataset] = {}
        for name, method in METHODS.items():
            predictions = {}
            for sid, sample in data.items():
                mean, sd = method(sample, manifest[sid]["mask_kind"])
                predictions[sid] = {"mean": mean, "std": sd}
            scores = client.check(predictions, dataset, verbose=False, show_maps=False)
            out[dataset][name] = {"overall": scores["overall"], "by_group": scores["by_group"]}
            o = scores["overall"]
            print(
                f"{dataset:14s} {name:32s} nrmse {o['nrmse']:.4f}  crps {o['crps']:.4f}  "
                f"calibration error {o['calib_error']:.3f}  coverage90 {o['coverage_90']:.3f}",
                flush=True,
            )
    (REPO / "results" / "transfer_1_27.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
