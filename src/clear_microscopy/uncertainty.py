"""Error bars for heights predicted away from the AFM: split-conformal intervals conditioned on distance and relief.

Held-out errors are binned by distance to the nearest training AFM pixel (a Mondrian partition) and, optionally,
divided by the local relief of the predicted map plus a small floor, because both the distance and the roughness of
the surface set how wrong a slope-integrated height can be. The quantiles of the scaled errors give the interval
half-width at any pixel. Pixels whose features lie outside the training distribution are flagged as novel: there the
interval is not trusted and the pixel is reported as not measurable from BSD.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

DISTANCE_BINS_UM = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, np.inf)
RELIEF_FLOOR_NM = 2.0


def distance_to(mask, pixel_um: float):
    """Distance (um) from every pixel to the nearest True pixel of ``mask``."""
    return ndimage.distance_transform_edt(~mask) * pixel_um


def local_relief(z, pixel_um: float, sigma_um: float = 1.5):
    """Local standard deviation of a height map in a Gaussian window (same units as ``z``)."""
    s = sigma_um / pixel_um
    mean = ndimage.gaussian_filter(z, s)
    mean_sq = ndimage.gaussian_filter(z * z, s)
    return np.sqrt(np.clip(mean_sq - mean * mean, 0, None))


def novelty(f, train, n_components: int = 12, quantile: float = 0.995):
    """Feature-space novelty: PCA-whitened Mahalanobis distance, divided by its ``quantile`` on training pixels.

    Values above 1 mean the pixel looks unlike anything the AFM covered.
    """
    x = f.reshape(-1, f.shape[-1])
    xt = x[train.ravel() & np.isfinite(x).all(1)]
    sample = xt[:: max(1, len(xt) // 50_000)]
    mean = xt.mean(0)
    _, s, vt = np.linalg.svd(sample - mean, full_matrices=False)
    k = min(n_components, vt.shape[0])
    sd = s[:k] / np.sqrt(max(1, len(sample) - 1))

    def distance(a):
        return np.sqrt(((((np.nan_to_num(a) - mean) @ vt[:k].T) / sd) ** 2).sum(1))

    return (distance(x) / np.quantile(distance(xt), quantile)).reshape(f.shape[:2])


def conformal_table(records, levels=(0.68, 0.95), relief_scaled: bool = True, bins=DISTANCE_BINS_UM):
    """Quantiles of |error| (divided by local relief + floor if ``relief_scaled``) per distance bin."""
    import pandas as pd

    r = records.copy()
    r["bin"] = pd.cut(r.d_um, bins, right=False)
    scale = (r.relief_nm + RELIEF_FLOOR_NM) if relief_scaled else 1.0
    r["score"] = r.err_nm.abs() / scale
    table = r.groupby("bin", observed=True)["score"].quantile(list(levels)).unstack()
    table.columns = [f"q{round(level * 100)}" for level in levels]
    return table


def halfwidth_nm(table, d_um, relief_nm, level: float = 0.95, relief_scaled: bool = True, bins=DISTANCE_BINS_UM):
    """Interval half-width (nm) at a distance from the nearest AFM pixel and a local relief."""
    index = np.clip(np.digitize(d_um, bins[1:-1]), 0, len(table) - 1)
    q = table[f"q{round(level * 100)}"].to_numpy()[index]
    return q * ((relief_nm + RELIEF_FLOOR_NM) if relief_scaled else 1.0)


def coverage(records, levels=(0.68, 0.95), relief_scaled: bool = True) -> list:
    """Leave-one-fold-out check: calibrate on the other folds; coverage and mean half-width on the held-out one."""
    rows = []
    for fold in records.fold.unique():
        calibration, held_out = records[records.fold != fold], records[records.fold == fold]
        table = conformal_table(calibration, levels, relief_scaled)
        for level in levels:
            hw = halfwidth_nm(table, held_out.d_um.to_numpy(), held_out.relief_nm.to_numpy(), level, relief_scaled)
            covered = np.abs(held_out.err_nm.to_numpy()) <= hw
            rows.append(
                {"fold": fold, "level": level, "coverage": float(covered.mean()), "halfwidth_nm": float(hw.mean())}
            )
    return rows
