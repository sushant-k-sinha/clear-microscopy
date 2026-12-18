"""Four-quadrant backscattered-electron detector (BSD): composition and slope signals, and height anchored to AFM.

The sum of the four quadrants tracks the backscatter coefficient (composition); differences between opposite
quadrants, divided by the sum, are to first order proportional to the local surface slope. Quadrant names follow
the detector's own layout.

The height model predicts AFM slopes from multi-scale quadrant and SE features (ridge regression), integrates them,
and stacks the result band by band with the shape-from-shading map supplied with the data and the BSD sum, with
weights fitted on cross-fitted predictions. Anchoring the stacked slopes to the measured AFM by weighted least squares
gives absolute height. Everything is evaluated on held-out quadrants of the AFM area.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft, ndimage, sparse
from scipy.sparse.linalg import cg

from . import align, uncertainty
from .data import downsample, downsampled_extent, fill_nan, load

QUADRANTS = ("NE", "NW", "SE", "SW")
K_NOMINAL = float(np.sqrt(2) / np.tan(np.deg2rad(28.0)))  # detector geometry: sqrt(2) cot(28 deg), cosine emitter
BAND_EDGES_UM = (0.5, 2.0, 4.0)  # wavelength edges of the per-band stack
LONG_BAND_TRUST_R = 0.8  # pin the longest band to shape-from-shading if it agrees this well with training AFM


def total_signal(quadrants: dict):
    """Sum of the four quadrant images."""
    return quadrants["NE"] + quadrants["NW"] + quadrants["SE"] + quadrants["SW"]


def slope_signals(quadrants: dict):
    """Normalised x- and y-slope signals in the detector's geometry; the surface slope is ``-k`` times the signal."""
    total = total_signal(quadrants)
    sx = (quadrants["NW"] + quadrants["SE"] - quadrants["NE"] - quadrants["SW"]) / total
    sy = (quadrants["NW"] + quadrants["SW"] - quadrants["SE"] - quadrants["NE"]) / total
    return sx, sy


def saddle_signal(quadrants: dict):
    """The quadrant combination orthogonal to both slopes, divided by the sum: it responds to curvature, not slope."""
    return (quadrants["NW"] + quadrants["NE"] - quadrants["SE"] - quadrants["SW"]) / total_signal(quadrants)


def integrate(gx, gy, pixel_um: float = 1.0):
    """Least-squares height from slopes (Neumann boundary, DCT Poisson solver; Simchony et al. 1990), mean zero.

    The pixel-centre slopes are moved to the half-pixel forward-difference grid, so that the backward-difference
    divergence equals the five-point Laplacian that the DCT diagonalises.
    """
    gx, gy = fill_nan(gx), fill_nan(gy)
    ny, nx = gx.shape
    px_half = np.zeros_like(gx)
    py_half = np.zeros_like(gy)
    px_half[:, :-1] = 0.5 * (gx[:, :-1] + gx[:, 1:]) * pixel_um
    py_half[:-1, :] = 0.5 * (gy[:-1, :] + gy[1:, :]) * pixel_um
    divergence = np.zeros_like(gx)
    divergence[:, 0] += px_half[:, 0]
    divergence[:, 1:] += px_half[:, 1:] - px_half[:, :-1]
    divergence[0, :] += py_half[0, :]
    divergence[1:, :] += py_half[1:, :] - py_half[:-1, :]
    kx, ky = np.meshgrid(np.pi * np.arange(nx) / nx, np.pi * np.arange(ny) / ny)
    eigen = (2 * np.cos(kx) - 2) + (2 * np.cos(ky) - 2)
    eigen[0, 0] = 1.0
    z_hat = fft.dctn(divergence, type=2, norm="ortho") / eigen
    z_hat[0, 0] = 0.0
    z = fft.idctn(z_hat, type=2, norm="ortho")
    return z - z.mean()


def quadrant_slope_height(quadrants: dict, pixel_um: float, k: float = K_NOMINAL):
    """Quadrant-slope baseline height (um): ``dz/dx = -k Sx``, ``dz/dy = -k Sy``, integrated; lowest point 0.

    The mean of each slope signal is removed first: the quadrants are not gain-balanced, and an offset would
    integrate into a ramp. Array rows point down, so ``dz/drow = +k Sy``.
    """
    sx, sy = slope_signals(quadrants)
    z = integrate(-k * (sx - np.nanmean(sx)), k * (sy - np.nanmean(sy)), pixel_um)
    return z - np.nanmin(z)


@dataclass
class HeightStack:
    """Inputs of the height model on one grid: quadrants, SE, AFM trace and retrace, and the supplied shape-from-shading
    map."""

    sample: str
    pixel_um: float
    extent: tuple
    quadrants: dict
    se: np.ndarray
    trace_um: np.ndarray
    retrace_um: np.ndarray
    sfs_um: np.ndarray

    @property
    def reference(self):
        """Mean of AFM trace and retrace (noise reduced by sqrt 2); NaN where not measured."""
        return 0.5 * (self.trace_um + self.retrace_um)

    def reference_noise_um(self, mask=None) -> float:
        """Noise of the reference from trace minus retrace: std / 2 for the mean of the two."""
        diff = self.trace_um - self.retrace_um
        use = np.isfinite(diff) if mask is None else mask & np.isfinite(diff)
        return float(np.std(diff[use]) / 2)


def height_stack(sample: str, factor: int = 2) -> HeightStack:
    """Brass (reference: AFM height) or polymer (reference: FIRE topography, which passes the SNR check)."""
    if sample == "brass":
        folder, grid_file, sfs_file = (
            "SEM_BSD_AFM/",
            "sem_secondary_electron.tif",
            "height_shape_from_shading_processed.tif",
        )
        trace_file, retrace_file = "afm_height_trace_processed.tif", "afm_height_retrace_processed.tif"
        pair, se_file, quadrant_name = "brass: AFM height -> BSD height", None, "bsd_{}.tif"
    else:
        folder, grid_file, sfs_file = (
            "fine_area/SEM_BSD_AFM/",
            "bsd_composition.tif",
            "bsd_height_shape_from_shading.tif",
        )
        trace_file, retrace_file = "fire_topography_trace_processed.tif", "fire_topography_retrace_processed.tif"
        pair, se_file, quadrant_name = "polymer: FIRE stiffness -> BSD composition", "sem_se_7p5kV.tif", "bsd_{}.tif"
    offsets = align.load_offsets(sample)
    grid = load(sample, folder + grid_file)

    def on_grid(path, transform):
        channel = load(sample, folder + path)
        return downsample(align.place(channel.data, channel.extent, grid.extent, grid.shape, transform), factor)

    names = {k: k if sample == "brass" else k.lower() for k in QUADRANTS}
    quadrants = {
        k: downsample(fill_nan(load(sample, folder + quadrant_name.format(names[k])).data), factor) for k in QUADRANTS
    }
    if se_file is None:
        se = downsample(grid.data, factor)
    else:
        se = on_grid(se_file, offsets["polymer: SE 7.5 kV vs BSD composition (control)"]["transform"])
    transform = offsets[pair]["transform"]
    return HeightStack(
        sample,
        grid.pixel_um * factor,
        downsampled_extent(grid.extent, grid.shape, factor),
        quadrants,
        se,
        on_grid(trace_file, transform),
        on_grid(retrace_file, transform),
        downsample(load(sample, folder + sfs_file).data, factor),
    )


def pearson(a, b, mask=None) -> float:
    use = np.isfinite(a) & np.isfinite(b) if mask is None else mask & np.isfinite(a) & np.isfinite(b)
    x, y = a[use] - a[use].mean(), b[use] - b[use].mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def remove_plane(z, mask=None):
    """Subtract the least-squares plane fitted on the finite (and masked) pixels."""
    z = np.asarray(z, float)
    use = np.isfinite(z) if mask is None else mask & np.isfinite(z)
    yy, xx = np.mgrid[0 : z.shape[0], 0 : z.shape[1]]
    coef = np.linalg.lstsq(np.stack([xx[use], yy[use], np.ones(use.sum())], 1), z[use], rcond=None)[0]
    return z - (coef[0] * xx + coef[1] * yy + coef[2])


def bandpass(z, pixel_um: float, long_um: float | None = None, short_um: float | None = None):
    """Keep wavelengths between ``short_um`` and ``long_um`` (Gaussian difference filter; FWHM = wavelength)."""
    z = np.asarray(z, float)
    filled = np.where(np.isfinite(z), z, np.nanmean(z))
    out = filled.copy()
    if short_um:
        out = ndimage.gaussian_filter(out, short_um / pixel_um / 2.355)
    if long_um:
        out = out - ndimage.gaussian_filter(out if short_um else filled, long_um / pixel_um / 2.355)
    out[~np.isfinite(z)] = np.nan
    return out


def shape_metrics(pred, ref, mask) -> dict:
    """Correlation and RMSE (nm) after removing offset and plane fitted on the evaluated pixels only."""
    use = mask & np.isfinite(pred) & np.isfinite(ref)
    corrected = remove_plane(np.where(use, ref - pred, np.nan), mask=use)
    fitted = np.where(use, ref - corrected, np.nan)
    residual = (ref - fitted)[use]
    return {"r": pearson(fitted, ref, use), "rmse_nm": float(np.sqrt(np.mean(residual**2)) * 1e3), "n": int(use.sum())}


def absolute_metrics(pred, ref, mask) -> dict:
    """Nothing fitted on the evaluated pixels: what a user gets from the delivered map."""
    use = mask & np.isfinite(pred) & np.isfinite(ref)
    diff = (pred - ref)[use]
    return {
        "r": pearson(pred, ref, use),
        "rmse_nm": float(np.sqrt(np.mean(diff**2)) * 1e3),
        "bias_nm": float(diff.mean() * 1e3),
    }


def quadrant_folds(mask, margin_px: int = 0) -> list:
    """Leave-one-quadrant-out spatial folds over a measured area: ``[(name, train, test), ...]`` with a guard band."""
    rows, cols = np.where(mask)
    row_mid, col_mid = np.median(rows), np.median(cols)
    r, c = np.indices(mask.shape)
    quarters = {
        "NW": (r < row_mid) & (c < col_mid),
        "NE": (r < row_mid) & (c >= col_mid),
        "SW": (r >= row_mid) & (c < col_mid),
        "SE": (r >= row_mid) & (c >= col_mid),
    }
    folds = []
    for name, quarter in quarters.items():
        guard = ndimage.binary_dilation(quarter, iterations=margin_px) if margin_px else quarter
        folds.append((name, mask & ~guard, mask & quarter))
    return folds


def features(stack: HeightStack, scales=(1, 2, 4, 8)):
    """Standardised multi-scale features: normalised quadrants, slope signals, log sum and its gradients, SE."""
    ne, nw, se_q, sw = (stack.quadrants[k] for k in QUADRANTS)
    total = ne + nw + se_q + sw
    base = {
        "nNE": ne / total,
        "nNW": nw / total,
        "nSE": se_q / total,
        "nSW": sw / total,
        "Sx": (nw + se_q - ne - sw) / total,
        "Sy": (nw + sw - se_q - ne) / total,
        "D_NE_SW": (ne - sw) / total,
        "D_NW_SE": (nw - se_q) / total,
        "logS": np.log(total),
    }
    columns = []
    for s in scales:
        columns += [ndimage.gaussian_filter(v, s) for v in base.values()]
        gy, gx = np.gradient(ndimage.gaussian_filter(base["logS"], s))
        columns += [gx, gy]
    log_se = np.log(np.clip(fill_nan(stack.se), 1e-6, None))
    for s in scales:
        smoothed = ndimage.gaussian_filter(log_se, s)
        gy, gx = np.gradient(smoothed)
        columns += [smoothed, gx, gy]
    f = np.stack(columns, -1)
    return (f - np.nanmean(f, (0, 1))) / (np.nanstd(f, (0, 1)) + 1e-12)


def slope_targets(height_um, pixel_um: float, sigma_px: float = 2.0):
    """AFM slopes after smoothing to about the BSD resolution; NaN near and outside the edge of the measured area."""
    measured = np.isfinite(height_um)
    gy, gx = np.gradient(ndimage.gaussian_filter(fill_nan(height_um), sigma_px), pixel_um)
    edge = ~ndimage.binary_erosion(measured, iterations=int(np.ceil(3 * sigma_px)) + 1)
    gx[edge] = np.nan
    gy[edge] = np.nan
    return gx, gy


def ridge_slopes(f, gx, gy, train, alpha: float = 1.0, max_train: int = 120_000, seed: int = 0):
    """Ridge regression (with intercept) from features to AFM slopes on ``train``; predictions on the whole grid."""
    x = f.reshape(-1, f.shape[-1])
    yx, yy = gx.ravel(), gy.ravel()
    index = np.flatnonzero(train.ravel() & np.isfinite(yx) & np.isfinite(yy) & np.isfinite(x).all(1))
    rows = np.random.default_rng(seed).choice(index, size=min(max_train, len(index)), replace=False)
    xs = x[rows]
    x_mean = xs.mean(0)
    xc = xs - x_mean
    gram = xc.T @ xc + alpha * np.eye(xc.shape[1])
    x_all = np.nan_to_num(x)
    predictions = []
    for y in (yx[rows], yy[rows]):
        w = np.linalg.solve(gram, xc.T @ (y - y.mean()))
        predictions.append(((x_all - x_mean) @ w + y.mean()).reshape(f.shape[:2]))
    return predictions[0], predictions[1]


def band_split(z, pixel_um: float, edges_um=BAND_EDGES_UM) -> list:
    """Additive bands, short to long wavelength (Gaussian differences); they sum back to ``z``."""
    z = fill_nan(z)
    lows = [bandpass(z, pixel_um, short_um=c) for c in edges_um]
    return [z - lows[0]] + [lows[i] - lows[i + 1] for i in range(len(lows) - 1)] + [lows[-1]]


def calibrate_sfs(sfs, ref, train):
    """Fit ``ref ~ a * sfs + plane`` on the training AFM; returns the absolute map everywhere and the coefficients."""
    v = fill_nan(sfs)
    use = train & np.isfinite(ref) & np.isfinite(v)
    yy, xx = np.indices(v.shape)
    coef = np.linalg.lstsq(np.c_[v[use], xx[use], yy[use], np.ones(use.sum())], ref[use], rcond=None)[0]
    return coef[0] * v + coef[1] * xx + coef[2] * yy + coef[3], coef


def _spectral_weights(estimates: dict, ref, train, pixel_um, edges_um, fixed_last=None, ridge=1e-3, erode_px=4):
    """Per-band least-squares weights of the estimates on the training AFM (reference masked before filtering)."""
    names = list(estimates)
    masked = {n: band_split(np.where(train, estimates[n], np.nan), pixel_um, edges_um) for n in names}
    ref_bands = band_split(np.where(train, ref, np.nan), pixel_um, edges_um)
    fit = ndimage.binary_erosion(train, iterations=erode_px) & np.isfinite(ref)
    yy, xx = np.indices(ref.shape)
    weights = []
    for k in range(len(edges_um) + 1):
        last = k == len(edges_um)
        if last and fixed_last is not None:
            weights.append({n: fixed_last.get(n, 0.0) for n in names})
            continue
        x = np.stack([masked[n][k][fit] for n in names], 1)
        y = ref_bands[k][fit]
        if last:  # offset and tilt are nuisance in the longest band: absorbed, not learned
            scale = np.std(x)
            x = np.c_[x, xx[fit] * scale / xx.max(), yy[fit] * scale / yy.max(), np.full(fit.sum(), scale)]
        penalty = ridge * np.trace(x.T @ x) / x.shape[1] * np.eye(x.shape[1])
        c = np.linalg.solve(x.T @ x + penalty, x.T @ y)[: len(names)]
        weights.append(dict(zip(names, c.astype(float), strict=True)))
    return weights


def stacked_height(stack: HeightStack, f, train, sigma_px: float = 2.0, margin_px: int = 6, edges_um=BAND_EDGES_UM):
    """Per-band stack of {SFS, learned-slope height, BSD-sum proxy}; weights fitted on cross-fitted predictions.

    Returns the stacked height, the same stack from out-of-fold members (honest on ``train``), the band weights and
    the learned-slope height alone. Only relative shape is meaningful.
    """
    ref, px = stack.reference, stack.pixel_um
    gx, gy = slope_targets(ref, px, sigma_px)
    fx, fy = ridge_slopes(f, gx, gy, train)
    ox, oy = fx.copy(), fy.copy()
    for _, inner_train, inner_test in quadrant_folds(train, margin_px=margin_px):
        if inner_test.sum() == 0 or inner_train.sum() < 1000:
            continue
        px_, py_ = ridge_slopes(f, gx, gy, inner_train)
        ox[inner_test] = px_[inner_test]
        oy[inner_test] = py_[inner_test]
    learned_full, learned_oof = integrate(fx, fy, px), integrate(ox, oy, px)
    sfs = fill_nan(stack.sfs_um)
    composition = ndimage.gaussian_filter(np.log(total_signal(stack.quadrants)), 1.0)
    members_oof = {"sfs": sfs, "learned": learned_oof, "bsd_sum": composition}
    members_full = {"sfs": sfs, "learned": learned_full, "bsd_sum": composition}
    fit = ndimage.binary_erosion(train, iterations=4) & np.isfinite(ref)
    sfs_long = band_split(remove_plane(np.where(train, stack.sfs_um, np.nan), mask=train), px, edges_um)[-1]
    ref_long = band_split(remove_plane(np.where(train, ref, np.nan), mask=train), px, edges_um)[-1]
    long_r = pearson(sfs_long, ref_long, fit)
    fixed = {"sfs": float(calibrate_sfs(stack.sfs_um, ref, train)[1][0])} if long_r >= LONG_BAND_TRUST_R else None
    weights = _spectral_weights(members_oof, ref, train, px, edges_um, fixed_last=fixed)
    bands_oof = {n: band_split(v, px, edges_um) for n, v in members_oof.items()}
    bands_full = {n: band_split(v, px, edges_um) for n, v in members_full.items()}
    z = sum(w[n] * bands_full[n][b] for b, w in enumerate(weights) for n in w)
    z_oof = sum(w[n] * bands_oof[n][b] for b, w in enumerate(weights) for n in w)
    return z, z_oof, weights, learned_full, long_r


def _difference_operators(ny: int, nx: int):
    index = np.arange(ny * nx).reshape(ny, nx)

    def operator(i0, i1):
        n = len(i0)
        data = np.r_[-np.ones(n), np.ones(n)]
        return sparse.csr_matrix((data, (np.r_[np.arange(n), np.arange(n)], np.r_[i0, i1])), shape=(n, ny * nx))

    return operator(index[:, :-1].ravel(), index[:, 1:].ravel()), operator(index[:-1, :].ravel(), index[1:, :].ravel())


def fuse_with_afm(gx, gy, pixel_um, anchor_um, anchor_mask, sigma_slope, sigma_anchor_um, tol=1e-7, maxiter=4000):
    """Height that honours the AFM where measured and the slopes elsewhere (weighted least squares, Jacobi CG).

    Minimises ``sum_edges (dz - g px)^2 / (sigma_slope px)^2 + sum_anchors (z - a)^2 / sigma_anchor^2``.
    """
    ny, nx = gx.shape
    dx, dy = _difference_operators(ny, nx)
    wx = np.full((ny, nx - 1), 1.0 / (sigma_slope * pixel_um) ** 2)
    wy = np.full((ny - 1, nx), 1.0 / (sigma_slope * pixel_um) ** 2)
    gx_edge = 0.5 * (gx[:, :-1] + gx[:, 1:])
    gy_edge = 0.5 * (gy[:-1, :] + gy[1:, :])
    anchored = anchor_mask.ravel() & np.isfinite(anchor_um.ravel())
    wa = np.where(anchored, 1.0 / sigma_anchor_um**2, 0.0)
    a = (dx.T @ sparse.diags(wx.ravel()) @ dx + dy.T @ sparse.diags(wy.ravel()) @ dy + sparse.diags(wa + 1e-12)).tocsr()
    b = (
        dx.T @ (wx.ravel() * gx_edge.ravel() * pixel_um)
        + dy.T @ (wy.ravel() * gy_edge.ravel() * pixel_um)
        + wa * np.nan_to_num(anchor_um.ravel())
    )
    z0 = integrate(gx, gy, pixel_um)
    if anchored.any():
        z0 = z0 + (np.nanmean(anchor_um.ravel()[anchored]) - z0.ravel()[anchored].mean())
    z, _ = cg(a, b, x0=z0.ravel(), M=sparse.diags(1.0 / a.diagonal()), rtol=tol, maxiter=maxiter)
    return z.reshape(ny, nx)


def run_fold(stack: HeightStack, f, train, sigma_px: float = 2.0) -> dict:
    """Everything learned from the AFM inside ``train``; predictions cover the whole grid (heights in um)."""
    ref, px = stack.reference, stack.pixel_um
    gx, gy = slope_targets(ref, px, sigma_px)
    stacked, stacked_oof, weights, learned, long_r = stacked_height(stack, f, train, sigma_px=sigma_px)
    sfs_abs, _ = calibrate_sfs(stack.sfs_um, ref, train)
    oy, ox = np.gradient(stacked_oof, px)  # honest slope error on the training area
    sigma_slope = float(np.sqrt(np.nanmean(np.r_[(ox - gx)[train], (oy - gy)[train]] ** 2)))
    noise = stack.reference_noise_um(train)
    sigma_anchor = max(noise if np.isfinite(noise) else 0.005, 0.002)
    hy, hx = np.gradient(stacked, px)
    vy, vx = np.gradient(sfs_abs, px)
    return {
        "stacked": stacked,
        "learned": learned,
        "sfs_abs": sfs_abs,
        "weights": weights,
        "long_band_r": long_r,
        "fused": fuse_with_afm(hx, hy, px, ref, train, sigma_slope, sigma_anchor),
        "sfs_fused": fuse_with_afm(vx, vy, px, ref, train, sigma_slope, sigma_anchor),
        "sigma_slope": sigma_slope,
        "sigma_anchor_um": sigma_anchor,
    }


def evaluate(stack: HeightStack, f, folds, relief_sigma_um: float = 1.5, held_out=None):
    """Spatial cross-validation: per-fold metrics and per-pixel held-out error records (for conformal intervals).

    Pass a dict as ``held_out`` to receive out-of-fold maps in it: each pixel of the AFM field predicted by the fold
    that did not train on it ("fused": ours, "sfs_abs": the shape-from-shading baseline with a fitted scale).
    """
    import pandas as pd

    ref = stack.reference
    rows, records = [], []
    if held_out is not None:
        held_out.update({key: np.full(ref.shape, np.nan) for key in ("fused", "sfs_abs")})
    for name, train, test in folds:
        out = run_fold(stack, f, train)
        if held_out is not None:
            for key in ("fused", "sfs_abs"):
                held_out[key][test] = out[key][test]
        r_tr = pearson(stack.trace_um, stack.retrace_um, test)
        row = {
            "fold": name,
            "ref_std_nm": float(np.nanstd(ref[test]) * 1e3),
            "ceiling_r": float(np.sqrt(2 * r_tr / (1 + r_tr))) if r_tr > 0 else np.nan,
        }
        for key in ("sfs_abs", "learned", "stacked"):
            m = shape_metrics(out[key], ref, test)
            row[f"{key}_shape_r"], row[f"{key}_shape_rmse_nm"] = m["r"], m["rmse_nm"]
        for key in ("sfs_abs", "sfs_fused", "fused"):
            row[f"{key}_abs_rmse_nm"] = absolute_metrics(out[key], ref, test)["rmse_nm"]
        rows.append(row)
        use = test & np.isfinite(ref)
        records.append(
            pd.DataFrame(
                {
                    "fold": name,
                    "d_um": uncertainty.distance_to(train, stack.pixel_um)[use],
                    "relief_nm": uncertainty.local_relief(out["stacked"], stack.pixel_um, relief_sigma_um)[use] * 1e3,
                    "novelty": uncertainty.novelty(f, train)[use],
                    "err_nm": (out["fused"] - ref)[use] * 1e3,
                    "err_sfs_nm": (out["sfs_abs"] - ref)[use] * 1e3,
                }
            )
        )
    return rows, pd.concat(records, ignore_index=True)


def height_map(stack: HeightStack, f, records, level: float = 0.95) -> dict:
    """Metric height over the whole BSD field, anchored to all AFM, with a conformal half-width map (nm).

    ``records`` are the held-out error records from :func:`evaluate`; they calibrate the half-width against the
    distance to the nearest AFM pixel and the local relief. Where AFM was measured, the half-width is the AFM's own
    noise. ``novel`` marks BSD-only pixels whose features lie outside the training distribution: there the height is
    an extrapolation and should be reported as not measurable.
    """
    from scipy.stats import norm

    measured = np.isfinite(stack.reference)
    out = run_fold(stack, f, measured)
    table = uncertainty.conformal_table(records)
    distance = uncertainty.distance_to(measured, stack.pixel_um)
    relief_nm = uncertainty.local_relief(out["stacked"], stack.pixel_um) * 1e3
    halfwidth = uncertainty.halfwidth_nm(table, distance, relief_nm, level)
    halfwidth[measured] = norm.ppf(0.5 + level / 2) * out["sigma_anchor_um"] * 1e3
    novel = (uncertainty.novelty(f, measured) > 1) & ~measured
    return {
        "height_um": out["fused"],
        "halfwidth_nm": halfwidth,
        "distance_um": distance,
        "novel": novel,
        "afm_measured": measured,
    }
