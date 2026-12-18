"""Registration (the "link" step): placing every channel in one frame, with the uncertainty of each alignment.

Convention: ``offset_um = (dx, dy)`` means a feature at stage position ``p`` in the fixed channel sits at ``p + offset``
in the moving channel's own coordinates, so the moving channel is placed by sampling it at ``p + offset``.

:func:`register` estimates one pair in four steps:

1. Masked normalised cross-correlation (NCC) for every integer shift on a common canvas, computed with FFTs so partial
   overlaps and missing pixels are handled exactly (Padfield 2012).
2. A posterior over the offset: ``log L = -(N_eff / 2) log(1 - rho^2)`` with ``N_eff`` the overlap divided by the
   image correlation area, plus a broad Gaussian prior. Secondary modes are reported, since periodic structures alias.
3. A sub-pixel search around the best shift gives the posterior mean and covariance.
4. The overlap is split into 3 x 3 blocks registered separately; their spread adds a systematic uncertainty, and an
   affine fit of the block offsets seeds a similarity fit (translation, scale, rotation) that is used only when BIC
   strongly prefers it, scale or rotation is significant, and the block residuals shrink.

:func:`run_registration` applies this to every channel pair of a sample and returns rows for
``results/registration.json``. Downstream code reads them with :func:`load_offsets`, places a channel with
:func:`place`, and propagates alignment uncertainty with :func:`sample_transforms`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize
from scipy.signal import fftconvolve

from .data import RESULTS, downsample, downsampled_extent, load, overlap, resample

IDENTITY = {"shift_um": (0.0, 0.0), "rot_deg": 0.0, "scale": 1.0, "center": None}


def load_offsets(sample: str, path=None) -> dict:
    """Registered offsets for one sample: ``{pair name: entry}``.

    Each entry holds ``offset_um``, ``cov_um2``, ``sigma_um``, ``trust``, ``similarity`` (or None) and ``transform``,
    the preferred model as keyword arguments for :func:`place`.
    """
    table = json.loads((path or RESULTS / "registration.json").read_text())
    return {row["pair"]: row for row in table[sample]}


def sample_transforms(entry: dict, n: int, rng) -> list[dict]:
    """Draws from the registration posterior of one pair (similarity model if preferred, else translation)."""
    similarity = entry.get("similarity") or {}
    if similarity.get("preferred") and similarity.get("cov") is not None:
        mean = np.r_[similarity["t_um"], similarity["scale"] - 1.0, similarity["rot_deg"]]
        draws = rng.multivariate_normal(mean, np.asarray(similarity["cov"]), size=n)
        center = tuple(similarity["pivot_um"])
        return [{"shift_um": (d[0], d[1]), "scale": 1.0 + d[2], "rot_deg": d[3], "center": center} for d in draws]
    draws = rng.multivariate_normal(np.asarray(entry["offset_um"], float), np.asarray(entry["cov_um2"]), size=n)
    return [{"shift_um": (d[0], d[1]), "scale": 1.0, "rot_deg": 0.0, "center": None} for d in draws]


def place(array, src_extent, dst_extent, dst_shape, transform: dict | None = None, order: int = 1):
    """Resample a channel onto a destination grid through a registration transform (identity if None)."""
    t = transform or IDENTITY
    center = t.get("center")
    return resample(
        array,
        src_extent,
        dst_extent,
        dst_shape,
        shift_um=tuple(t["shift_um"]),
        rot_deg=t.get("rot_deg", 0.0),
        scale=t.get("scale", 1.0),
        center=tuple(center) if center is not None else None,
        order=order,
    )


@dataclass(frozen=True)
class Preprocess:
    """How a channel becomes a registration feature image; lengths in micrometres."""

    highpass_um: float | None = None  # remove wavelengths longer than this
    lowpass_um: float | None = None  # blur to this resolution (e.g. the EDS interaction volume)
    log: bool = False  # log-transform (stiffness, counts)

    def apply(self, image, pixel_um: float):
        """Feature image (NaN outside the data) and its validity mask."""
        image = np.asarray(image, float)
        mask = np.isfinite(image)
        if not mask.any():
            return image, mask
        feature = np.where(mask, image, np.nanmean(image))
        if self.log:
            positive = image[mask & (image > 0)]
            floor = np.percentile(positive, 0.5) if positive.size else 1e-12
            feature = np.log(np.clip(feature, floor, None))
        if self.lowpass_um:
            feature = _nan_gaussian(np.where(mask, feature, np.nan), self.lowpass_um / pixel_um / 2.355)
        if self.highpass_um:
            feature = feature - _nan_gaussian(np.where(mask, feature, np.nan), self.highpass_um / pixel_um / 2.355)
        return np.where(mask, feature, np.nan), mask


def _nan_gaussian(image, sigma_px):
    """Gaussian filter that ignores NaN (normalised convolution)."""
    valid = np.isfinite(image)
    numerator = ndimage.gaussian_filter(np.where(valid, image, 0.0), sigma_px)
    weight = ndimage.gaussian_filter(valid.astype(float), sigma_px)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = numerator / weight
    out[weight < 1e-3] = np.nan
    return out


def _grid_shape(extent, pixel_um: float) -> tuple:
    return (
        int(round(abs(extent[3] - extent[2]) / pixel_um)) + 1,
        int(round(abs(extent[1] - extent[0]) / pixel_um)) + 1,
    )


def _canvas(extent, pad_um: float, pixel_um: float):
    x0, x1, y0, y1 = extent
    padded = (min(x0, x1) - pad_um, max(x0, x1) + pad_um, min(y0, y1) - pad_um, max(y0, y1) + pad_um)
    return padded, _grid_shape(padded, pixel_um)


def _ncc(a, b) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def masked_ncc(fixed, fixed_mask, moving, moving_mask, max_shift_px: int):
    """Masked NCC for every integer shift up to ``max_shift_px`` (Padfield 2012).

    Returns ``(ncc, overlap_px, uy, ux)``: ``ncc[i, j]`` compares ``moving(x - u)`` with ``fixed(x)`` for the shift
    ``u = (uy[i], ux[j])``. Shifts with tiny overlap are NaN.
    """
    f = np.where(fixed_mask, fixed, 0.0)
    g = np.where(moving_mask, moving, 0.0)
    mf = fixed_mask.astype(float)
    mg = moving_mask.astype(float)

    def correlate(a, b):
        return fftconvolve(a, b[::-1, ::-1], mode="full")

    n = np.rint(correlate(mf, mg))
    sum_f = correlate(f, mg)
    sum_g = correlate(mf, g)
    with np.errstate(invalid="ignore", divide="ignore"):
        numerator = correlate(f, g) - sum_f * sum_g / n
        var_f = np.clip(correlate(f * f, mg) - sum_f**2 / n, 0, None)
        var_g = np.clip(correlate(mf, g * g) - sum_g**2 / n, 0, None)
        denominator = np.sqrt(var_f * var_g)
        ncc = numerator / denominator
    ncc[(n < 16) | (denominator <= 0)] = np.nan
    ny, nx = f.shape
    rows = slice(ny - 1 - max_shift_px, ny + max_shift_px)
    cols = slice(nx - 1 - max_shift_px, nx + max_shift_px)
    return ncc[rows, cols], n[rows, cols], np.arange(-(ny - 1), ny)[rows], np.arange(-(nx - 1), nx)[cols]


def correlation_area_px(image, mask) -> float:
    """Area of the autocorrelation peak above 1/e, in pixels: the pixels per independent sample."""
    valid = mask & np.isfinite(image)
    if valid.sum() < 64:
        return 1.0
    centred = np.where(valid, image - image[valid].mean(), 0.0)
    spectrum = np.fft.rfft2(centred, s=(2 * centred.shape[0], 2 * centred.shape[1]))
    autocorr = np.fft.fftshift(np.fft.irfft2(np.abs(spectrum) ** 2))
    autocorr /= autocorr.max()
    labels, _ = ndimage.label(autocorr > np.exp(-1))
    centre = tuple(s // 2 for s in autocorr.shape)
    return float(max((labels == labels[centre]).sum(), 1))


def _log_posterior(ncc, overlap_px, area_px, prior_sigma_um, dx_um, dy_um, min_overlap_px):
    rho = np.clip(np.nan_to_num(ncc, nan=0.0), 0.0, 0.999)
    n_eff = overlap_px / max(area_px, 1.0)
    log_p = -0.5 * n_eff * np.log1p(-(rho**2)) - 0.5 * (dx_um**2 + dy_um**2) / prior_sigma_um**2
    log_p[(overlap_px < min_overlap_px) | ~np.isfinite(ncc)] = -np.inf
    return log_p


def _shifted(transform: dict, extra_shift) -> dict:
    return {
        **transform,
        "shift_um": (transform["shift_um"][0] + extra_shift[0], transform["shift_um"][1] + extra_shift[1]),
    }


def register(
    fixed,
    fixed_extent,
    moving,
    moving_extent,
    *,
    search_um: float,
    coarse_px_um: float,
    fine_px_um: float,
    prep_fixed: Preprocess,
    prep_moving: Preprocess,
    min_overlap_frac: float = 0.25,
    n_blocks: int = 3,
    fit_similarity: bool = True,
    similarity_prior: tuple = (0.05, 3.0),
) -> dict:
    """Register ``moving`` onto ``fixed``.

    Returns a dict with the posterior mean ``offset_um``, total covariance ``cov_um2`` (posterior, block spread and
    pixel quantisation), ``sigma_um``, ``ncc_registered``, ``ncc_nominal`` (at the stage coordinates), ``trust``
    (high, medium or low), ``second_mode``, ``blocks``, ``similarity`` (fitted model, or a ``skipped`` reason) and
    ``notes``.
    """
    prior_sigma_um = max(search_um, 1.0)
    notes = []
    canvas, canvas_shape = _canvas(fixed_extent, search_um, coarse_px_um)
    f_coarse, f_mask = prep_fixed.apply(resample(fixed, fixed_extent, canvas, canvas_shape), coarse_px_um)
    g_coarse, g_mask = prep_moving.apply(resample(moving, moving_extent, canvas, canvas_shape), coarse_px_um)
    f_mask &= np.isfinite(f_coarse)
    g_mask &= np.isfinite(g_coarse)
    if f_mask.sum() < 64 or g_mask.sum() < 64:
        raise ValueError("not enough valid pixels on the coarse canvas")
    max_shift = int(np.ceil(search_um / coarse_px_um))
    ncc, overlap_px, uy, ux = masked_ncc(f_coarse, f_mask, g_coarse, g_mask, max_shift)
    dy, dx = np.meshgrid(-uy * coarse_px_um, -ux * coarse_px_um, indexing="ij")  # offset = -u * pixel
    area_coarse = correlation_area_px(f_coarse, f_mask)
    log_p = _log_posterior(
        ncc, overlap_px, area_coarse, prior_sigma_um, dx, dy, min_overlap_frac * min(f_mask.sum(), g_mask.sum())
    )
    if not np.isfinite(log_p).any():
        raise ValueError("no shift with sufficient overlap")
    finite_log_p = np.where(np.isfinite(log_p), log_p, -np.inf)
    best = np.unravel_index(np.argmax(finite_log_p), log_p.shape)
    coarse_offset = (float(dx[best]), float(dy[best]))
    ncc_nominal = float(ncc[max_shift, max_shift])

    mode_sep_um = max(3 * np.sqrt(area_coarse / np.pi) * coarse_px_um, 4 * coarse_px_um)
    peaks = (finite_log_p == ndimage.maximum_filter(finite_log_p, size=5)) & np.isfinite(log_p)
    distance = np.hypot(dx - coarse_offset[0], dy - coarse_offset[1])
    candidates = peaks & (distance > mode_sep_um)
    second_mode = {}
    if candidates.any():
        j = np.unravel_index(np.argmax(np.where(candidates, finite_log_p, -np.inf)), log_p.shape)
        ratio = float(ncc[j] / ncc[best]) if ncc[best] > 0 else float("nan")
        second_mode = {"offset_um": (float(dx[j]), float(dy[j])), "distance_um": float(distance[j]), "ncc_ratio": ratio}

    # Sub-pixel search, restricted to where the moving field lands so small moving fields stay cheap.
    landed = tuple(np.add(moving_extent, (-coarse_offset[0], -coarse_offset[0], -coarse_offset[1], -coarse_offset[1])))
    fine_extent = overlap(fixed_extent, landed) or fixed_extent
    fine_shape = _grid_shape(fine_extent, fine_px_um)
    f_fine, f_fine_mask = prep_fixed.apply(resample(fixed, fixed_extent, fine_extent, fine_shape), fine_px_um)
    steps = np.arange(-2.5 * coarse_px_um, 2.5 * coarse_px_um + 1e-9, fine_px_um)
    fx, fy = coarse_offset[0] + steps, coarse_offset[1] + steps
    fine_ncc = np.full((len(fy), len(fx)), np.nan)
    fine_overlap = np.zeros_like(fine_ncc)
    for a, sy in enumerate(fy):
        for b, sx in enumerate(fx):
            g, g_valid = prep_moving.apply(
                resample(moving, moving_extent, fine_extent, fine_shape, shift_um=(sx, sy)), fine_px_um
            )
            ok = f_fine_mask & g_valid & np.isfinite(f_fine) & np.isfinite(g)
            if ok.sum() >= 64:
                fine_ncc[a, b] = _ncc(f_fine[ok], g[ok])
                fine_overlap[a, b] = ok.sum()
    area_fine = correlation_area_px(f_fine, f_fine_mask)
    grid_y, grid_x = np.meshgrid(fy, fx, indexing="ij")
    fine_log_p = _log_posterior(fine_ncc, fine_overlap, area_fine, prior_sigma_um, grid_x, grid_y, 64)
    k = np.unravel_index(np.argmax(np.where(np.isfinite(fine_log_p), fine_log_p, -np.inf)), fine_ncc.shape)
    map_offset = (float(grid_x[k]), float(grid_y[k]))
    weight = np.exp(fine_log_p - np.nanmax(fine_log_p))
    weight[~np.isfinite(weight)] = 0
    weight /= weight.sum()
    mean = np.array([(weight * grid_x).sum(), (weight * grid_y).sum()])
    ddx, ddy = grid_x - mean[0], grid_y - mean[1]
    cov_post = np.array(
        [
            [(weight * ddx * ddx).sum(), (weight * ddx * ddy).sum()],
            [(weight * ddx * ddy).sum(), (weight * ddy * ddy).sum()],
        ]
    )
    if k[0] in (0, len(fy) - 1) or k[1] in (0, len(fx) - 1):
        notes.append("best sub-pixel shift on the edge of the search window")

    base = {"shift_um": map_offset, "scale": 1.0, "rot_deg": 0.0, "center": None}
    blocks = _block_offsets(
        fine_extent, fine_shape, f_fine, f_fine_mask, moving, moving_extent, base, prep_moving, fine_px_um, n_blocks
    )
    sigma_mean = blocks.get("sigma_mean_um", (0.0, 0.0))
    cov_blocks = np.diag(np.square(sigma_mean)) if blocks.get("n", 0) >= 3 else np.zeros((2, 2))
    cov = cov_post + cov_blocks + np.eye(2) * fine_px_um**2 / 12
    sigma = (float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1])))
    ncc_registered = float(np.nanmax(fine_ncc))

    ambiguity = second_mode.get("ncc_ratio", 0.0) if second_mode else 0.0
    if ncc_registered >= 0.4 and ambiguity < 0.8 and max(sigma) < 0.3:
        trust = "high"
    elif ncc_registered >= 0.2 and ambiguity < 0.9 and max(sigma) < 1.0:
        trust = "medium"
    else:
        trust = "low"
    if ambiguity >= 0.8:
        notes.append(
            f"secondary NCC mode {second_mode['distance_um']:.1f} um away with {ambiguity:.0%} of the best NCC "
            "(periodic structure)"
        )
    if ncc_registered < 0.2:
        notes.append(
            "best NCC below 0.2: the channels may share no features, or the field-of-view metadata may be wrong"
        )

    similarity = {}
    if fit_similarity and trust != "low":
        if blocks.get("n", 0) >= 4:
            similarity = _fit_similarity(
                f_fine,
                f_fine_mask,
                fine_extent,
                fine_shape,
                moving,
                moving_extent,
                prep_moving,
                fine_px_um,
                area_fine,
                tuple(mean),
                blocks,
                n_blocks,
                similarity_prior,
            )
        else:
            similarity = {"skipped": f"only {blocks.get('n', 0)} textured blocks (four needed)"}
    elif fit_similarity:
        similarity = {"skipped": "translation registration not trustworthy"}

    return {
        "offset_um": (float(mean[0]), float(mean[1])),
        "cov_um2": cov.tolist(),
        "sigma_um": sigma,
        "map_um": map_offset,
        "ncc_registered": ncc_registered,
        "ncc_nominal": ncc_nominal,
        "trust": trust,
        "second_mode": second_mode,
        "blocks": blocks,
        "similarity": similarity,
        "notes": notes,
    }


def _block_offsets(
    extent, shape, feature, mask, moving, moving_extent, base, prep_moving, pixel_um, n_blocks, half_steps=4
):
    """Register each of ``n_blocks x n_blocks`` blocks by a local extra translation on top of ``base``."""
    ny, nx = shape
    row_edges = np.linspace(0, ny, n_blocks + 1).astype(int)
    col_edges = np.linspace(0, nx, n_blocks + 1).astype(int)
    placed, _ = prep_moving.apply(place(moving, moving_extent, extent, shape, base), pixel_um)
    spread = np.nanstd(feature[mask])
    steps = np.arange(-half_steps, half_steps + 1) * pixel_um
    x0, x1, y0, y1 = extent
    # every block keeps the global pivot, otherwise scale and rotation would act about each block's own centre
    block_base = {**base, "center": base.get("center") or ((x0 + x1) / 2, (y0 + y1) / 2)}
    positions, offsets, residuals = [], [], []
    for i in range(n_blocks):
        for j in range(n_blocks):
            rows, cols = slice(row_edges[i], row_edges[i + 1]), slice(col_edges[j], col_edges[j + 1])
            f_block = feature[rows, cols]
            valid = mask[rows, cols] & np.isfinite(f_block) & np.isfinite(placed[rows, cols])
            if valid.mean() < 0.6 or np.nanstd(f_block[valid]) < 0.3 * spread:
                continue
            bx0 = x0 + col_edges[j] * (x1 - x0) / (nx - 1)
            bx1 = x0 + (col_edges[j + 1] - 1) * (x1 - x0) / (nx - 1)
            by0 = y0 + row_edges[i] * (y1 - y0) / (ny - 1)
            by1 = y0 + (row_edges[i + 1] - 1) * (y1 - y0) / (ny - 1)
            best = (-2.0, 0.0, 0.0)
            for sy in steps:
                for sx in steps:
                    g, _ = prep_moving.apply(
                        place(
                            moving, moving_extent, (bx0, bx1, by0, by1), f_block.shape, _shifted(block_base, (sx, sy))
                        ),
                        pixel_um,
                    )
                    ok = valid & np.isfinite(g)
                    if ok.sum() < 32:
                        continue
                    c = _ncc(f_block[ok], g[ok])
                    if c > best[0]:
                        best = (c, sx, sy)
            if best[0] <= 0.1:
                continue
            positions.append(((bx0 + bx1) / 2, (by0 + by1) / 2))
            offsets.append((base["shift_um"][0] + best[1], base["shift_um"][1] + best[2]))
            residuals.append((best[1], best[2]))
    out = {"n": len(offsets), "positions_um": positions, "offsets_um": offsets, "residuals_um": residuals}
    if len(offsets) >= 3:
        o = np.array(offsets)
        r = np.array(residuals)
        out["sigma_mean_um"] = (o.std(0, ddof=1) / np.sqrt(len(o))).tolist()
        out["rms_um"] = float(np.sqrt(((r - r.mean(0)) ** 2).sum(1).mean()))
    if len(offsets) >= 4:
        p = np.array(positions)
        design = np.c_[np.ones(len(p)), p - p.mean(0)]
        coef, *_ = np.linalg.lstsq(design, np.array(offsets), rcond=None)  # offset = t + A (p - p_mean)
        out["affine_A"] = coef[1:].T.tolist()
        out["affine_t_um"] = coef[0].tolist()
        out["pivot_um"] = p.mean(0).tolist()
    return out


def _block_similarity_cov(positions, residuals, pivot):
    """Covariance of (tx, ty, scale - 1, rotation in degrees) from a least-squares similarity fit of block residuals."""
    p = np.asarray(positions) - np.asarray(pivot)
    r = np.asarray(residuals)
    n = len(p)
    design = np.zeros((2 * n, 4))
    target = np.zeros(2 * n)
    design[0::2, 0] = 1
    design[0::2, 2] = p[:, 0]
    design[0::2, 3] = -p[:, 1]
    target[0::2] = r[:, 0]
    design[1::2, 1] = 1
    design[1::2, 2] = p[:, 1]
    design[1::2, 3] = p[:, 0]
    target[1::2] = r[:, 1]
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    rss = float(((target - design @ coef) ** 2).sum())
    cov = rss / max(2 * n - 4, 1) * np.linalg.pinv(design.T @ design)
    to_degrees = np.diag([1, 1, 1, 180 / np.pi])
    return to_degrees @ cov @ to_degrees


def _hessian(f, x, h):
    x = np.asarray(x, float)
    n = len(x)
    hess = np.zeros((n, n))
    f0 = f(x)
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = h[i]
        hess[i, i] = (f(x + ei) - 2 * f0 + f(x - ei)) / h[i] ** 2
        for j in range(i + 1, n):
            ej = np.zeros(n)
            ej[j] = h[j]
            hess[i, j] = hess[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (
                4 * h[i] * h[j]
            )
    return hess


def _fit_similarity(
    feature,
    mask,
    extent,
    shape,
    moving,
    moving_extent,
    prep_moving,
    pixel_um,
    area_px,
    translation,
    blocks,
    n_blocks,
    prior,
):
    """Translation, scale and rotation about the block centroid: ``p_moving = c + t + s R(theta) (p_fixed - c)``.

    Same NCC pseudo-likelihood as the translation search, weak Gaussian priors on scale and rotation, Laplace
    covariance from a numerical Hessian plus the covariance of the post-fit block residuals.
    """
    pivot = tuple(blocks["pivot_um"])
    affine = np.array(blocks["affine_A"])
    x0 = np.array([*blocks["affine_t_um"], np.trace(affine) / 2, np.degrees((affine[1, 0] - affine[0, 1]) / 2)])
    valid = mask & np.isfinite(feature)

    def ncc_and_overlap(params):
        t = {"shift_um": (params[0], params[1]), "scale": 1 + params[2], "rot_deg": params[3], "center": pivot}
        g, _ = prep_moving.apply(place(moving, moving_extent, extent, shape, t), pixel_um)
        ok = valid & np.isfinite(g)
        return (_ncc(feature[ok], g[ok]), int(ok.sum())) if ok.sum() >= 64 else (np.nan, 0)

    def negative_log_posterior(params):
        rho, n = ncc_and_overlap(params)
        if not np.isfinite(rho):
            return 1e12
        n_eff = n / max(area_px, 1.0)
        return (
            0.5 * n_eff * np.log1p(-(min(max(rho, 0.0), 0.999) ** 2))
            + 0.5 * (params[2] / prior[0]) ** 2
            + 0.5 * (params[3] / prior[1]) ** 2
        )

    simplex = np.array(
        [x0, x0 + [3 * pixel_um, 0, 0, 0], x0 + [0, 3 * pixel_um, 0, 0], x0 + [0, 0, 0.005, 0], x0 + [0, 0, 0, 0.3]]
    )
    opt = minimize(
        negative_log_posterior,
        x0,
        method="Nelder-Mead",
        options={"initial_simplex": simplex, "xatol": 1e-4, "fatol": 1e-3, "maxiter": 600},
    )
    xs = opt.x
    rho_s, n_s = ncc_and_overlap(xs)
    g, _ = prep_moving.apply(resample(moving, moving_extent, extent, shape, shift_um=tuple(translation)), pixel_um)
    ok = valid & np.isfinite(g)
    rho_t = _ncc(feature[ok], g[ok])
    n_eff = n_s / max(area_px, 1.0)
    delta_loglik = (
        -0.5 * n_eff * (np.log1p(-(min(max(rho_s, 0), 0.999) ** 2)) - np.log1p(-(min(max(rho_t, 0), 0.999) ** 2)))
    )
    delta_bic = -2 * delta_loglik + 2 * np.log(max(n_eff, 2.0))
    hess = _hessian(negative_log_posterior, xs, h=np.array([0.5 * pixel_um, 0.5 * pixel_um, 0.001, 0.05]))
    eigvals, eigvecs = np.linalg.eigh(0.5 * (hess + hess.T))
    floor = 1e-9 * max(eigvals.max(), 1e-9) + 1e-12
    cov_laplace = (
        eigvecs @ np.diag(1.0 / np.clip(eigvals, floor, None)) @ eigvecs.T if (eigvals > 0).any() else np.zeros((4, 4))
    )
    fitted = {"shift_um": (xs[0], xs[1]), "scale": 1 + xs[2], "rot_deg": xs[3], "center": pivot}
    after = _block_offsets(extent, shape, feature, mask, moving, moving_extent, fitted, prep_moving, pixel_um, n_blocks)
    cov_blocks = _block_similarity_cov(after["positions_um"], after["residuals_um"], pivot) if after["n"] >= 3 else 0
    cov = cov_laplace + cov_blocks + np.diag([pixel_um**2 / 12, pixel_um**2 / 12, 0, 0])
    sigma = np.sqrt(np.clip(np.diag(cov), 0, None))
    rms_before = float(blocks.get("rms_um", np.nan))
    rms_after = float(after.get("rms_um", np.nan))
    significant = abs(xs[2]) > 2 * sigma[2] or abs(xs[3]) > 2 * sigma[3]
    preferred = bool(delta_bic < -10 and significant and (not np.isfinite(rms_after) or rms_after <= rms_before + 1e-9))
    return {
        "t_um": (float(xs[0]), float(xs[1])),
        "scale": float(1 + xs[2]),
        "rot_deg": float(xs[3]),
        "pivot_um": pivot,
        "cov": cov.tolist(),
        "sigma": sigma.tolist(),
        "delta_bic": float(delta_bic),
        "block_rms_before_um": rms_before,
        "block_rms_after_um": rms_after,
        "preferred": preferred,
    }


def field_of_view_check(
    fixed,
    fixed_extent,
    moving,
    moving_extent,
    *,
    search_um,
    coarse_px_um,
    prep_fixed,
    prep_moving,
    min_overlap_frac=0.5,
) -> dict:
    """Register the moving channel at several assumed field-of-view factors; a strong preference for a factor far from
    1 means the scan-size metadata is wrong. Returns the table, the best and nominal rows, and ``mismatch``."""
    factors = np.array([1 / 4, 1 / 3, 0.4, 0.5, 2 / 3, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0])
    canvas, canvas_shape = _canvas(fixed_extent, search_um, coarse_px_um)
    f, f_mask = prep_fixed.apply(resample(fixed, fixed_extent, canvas, canvas_shape), coarse_px_um)
    f_mask &= np.isfinite(f)
    max_shift = int(np.ceil(search_um / coarse_px_um))
    cx, cy = (moving_extent[0] + moving_extent[1]) / 2, (moving_extent[2] + moving_extent[3]) / 2
    rows = []
    for factor in factors:
        extent = (
            cx + (moving_extent[0] - cx) * factor,
            cx + (moving_extent[1] - cx) * factor,
            cy + (moving_extent[2] - cy) * factor,
            cy + (moving_extent[3] - cy) * factor,
        )
        g, g_mask = prep_moving.apply(resample(moving, extent, canvas, canvas_shape), coarse_px_um)
        g_mask &= np.isfinite(g)
        if g_mask.sum() < 64:
            continue
        ncc, overlap_px, uy, ux = masked_ncc(f, f_mask, g, g_mask, max_shift)
        scores = np.where(
            overlap_px >= min_overlap_frac * min(f_mask.sum(), g_mask.sum()), np.nan_to_num(ncc, nan=-1), -1
        )
        i = np.unravel_index(np.argmax(scores), scores.shape)
        rows.append(
            {
                "factor": float(factor),
                "fov_um": float(abs(extent[1] - extent[0])),
                "ncc": float(scores[i]),
                "offset_um": (float(-ux[i[1]] * coarse_px_um), float(-uy[i[0]] * coarse_px_um)),
            }
        )
    best = max(rows, key=lambda r: r["ncc"])
    nominal = next((r for r in rows if abs(r["factor"] - 1) < 1e-9), None)
    mismatch = (
        abs(best["factor"] - 1) > 0.1
        and nominal is not None
        and best["ncc"] >= 0.15
        and best["ncc"] >= 1.5 * max(nominal["ncc"], 1e-3)
    )
    return {"table": rows, "best": best, "nominal": nominal, "mismatch": bool(mismatch)}


@dataclass(frozen=True)
class Source:
    """A channel to register: an exported file, or one of the derived images below."""

    label: str
    path: str | None = None
    derived: str | None = None

    def load(self, sample: str):
        if self.derived == "eds_total_counts":
            cube = load(sample, "EDS/eds_spectral_cube_counts.npy")
            return np.asarray(cube.data).sum(-1).astype(float), cube.extent
        if self.derived == "se_60um_binned":
            se = load(sample, "AFM_SEM_EDS/se_60um_4000px.tif")
            return downsample(se.data, 4), downsampled_extent(se.extent, se.shape, 4)
        channel = load(sample, self.path)
        return channel.data, channel.extent


@dataclass(frozen=True)
class Pair:
    """One registration: which channels, how each is preprocessed, and the search settings (um)."""

    name: str
    fixed: Source
    moving: Source
    prep_fixed: Preprocess
    prep_moving: Preprocess
    search_um: float
    coarse_px_um: float
    fine_px_um: float
    control: bool = False  # same acquisition frame: the offset should be about zero
    why: str = ""


_B, _P, _PB, _W = "SEM_BSD_AFM/", "fine_area/SEM_BSD_AFM/", "broad_area/SEM_BSD_AFM/", "AFM_SEM_EDS/"
_SE_WIRE = Source("SE 60 um", derived="se_60um_binned")
PAIRS = {
    "brass": (
        Pair(
            "brass: SE vs BSD sum (control)",
            Source("SE", _B + "sem_secondary_electron.tif"),
            Source("BSD sum", _B + "composition_processed.tif"),
            Preprocess(highpass_um=1.5),
            Preprocess(highpass_um=1.5),
            search_um=2,
            coarse_px_um=0.1,
            fine_px_um=0.06,
            control=True,
            why="same beam raster",
        ),
        Pair(
            "brass: AFM height -> BSD height",
            Source("BSD SFS height", _B + "height_shape_from_shading_processed.tif"),
            Source("AFM height", _B + "afm_height_trace_processed.tif"),
            Preprocess(highpass_um=1.3),
            Preprocess(highpass_um=1.3),
            search_um=14,
            coarse_px_um=0.2,
            fine_px_um=0.05,
            why="both are surface height; the pit and scratches anchor it",
        ),
        Pair(
            "brass: EDS counts -> BSD height",
            Source("BSD SFS height", _B + "height_shape_from_shading_processed.tif"),
            Source("EDS total counts", derived="eds_total_counts"),
            Preprocess(lowpass_um=0.9),
            Preprocess(),
            search_um=8,
            coarse_px_um=0.45,
            fine_px_um=0.1,
            why="X-ray shadowing: the pit lowers the total counts",
        ),
    ),
    "polymer": (
        Pair(
            "polymer: SE 7.5 kV vs BSD composition (control)",
            Source("BSD composition", _P + "bsd_composition.tif"),
            Source("SE 7.5 kV", _P + "sem_se_7p5kV.tif"),
            Preprocess(highpass_um=2.5, lowpass_um=0.3),
            Preprocess(highpass_um=2.5, lowpass_um=0.3),
            search_um=2,
            coarse_px_um=0.1,
            fine_px_um=0.06,
            control=True,
            why="same region, equal stored origins, separate scans",
        ),
        Pair(
            "polymer: FIRE stiffness -> BSD composition",
            Source("BSD composition", _P + "bsd_composition.tif"),
            Source("FIRE log-stiffness", _P + "fire_stiffness_trace.tif"),
            Preprocess(highpass_um=4),
            Preprocess(highpass_um=4, log=True),
            search_um=9,
            coarse_px_um=0.2,
            fine_px_um=0.05,
            why="soft domains are dark in BSD (lower mean Z)",
        ),
        Pair(
            "polymer: AFM topography -> FIRE topography",
            Source("FIRE topography", _P + "fire_topography_trace_processed.tif"),
            Source("AFM topography", _P + "afm_topography_trace_processed.tif"),
            Preprocess(highpass_um=1.5),
            Preprocess(highpass_um=1.5),
            search_um=3,
            coarse_px_um=0.1,
            fine_px_um=0.045,
            why="two height scans of the same field",
        ),
        Pair(
            "polymer: broad AFM -> broad BSD height",
            Source("broad BSD height", _PB + "bsd_height_broad.tif"),
            Source("broad AFM topography", _PB + "afm_topography_trace.tif"),
            Preprocess(highpass_um=6),
            Preprocess(highpass_um=6),
            search_um=9,
            coarse_px_um=0.25,
            fine_px_um=0.06,
            why="a large boundary feature",
        ),
    ),
    "wire": (
        Pair(
            "wire: AFM 20 um -> SE 60 um",
            _SE_WIRE,
            Source("AFM 20 um", _W + "afm_topography_retrace_20um_500px.tif"),
            Preprocess(highpass_um=2.0),
            Preprocess(highpass_um=2.0),
            search_um=25,
            coarse_px_um=0.25,
            fine_px_um=0.08,
            why="bundle and grain texture; the hexagonal pattern can alias",
        ),
        Pair(
            "wire: EDS Nb 60 um -> SE 60 um",
            _SE_WIRE,
            Source("EDS Nb 60 um", _W + "eds_Nb_60um_1000px.tif"),
            Preprocess(lowpass_um=1.0, highpass_um=8),
            Preprocess(lowpass_um=0.5, highpass_um=8),
            search_um=6,
            coarse_px_um=0.25,
            fine_px_um=0.1,
            why="same experiment as SE, but a separately acquired map",
        ),
        Pair(
            "wire: 'AFM 60 um' (as labelled) -> SE 60 um",
            _SE_WIRE,
            Source("AFM 'labelled 60 um'", _W + "afm_topography_retrace_60um_500px.tif"),
            Preprocess(highpass_um=4.0),
            Preprocess(highpass_um=4.0),
            search_um=10,
            coarse_px_um=0.3,
            fine_px_um=0.12,
            why="the sidecar claims a correlated 60 um field",
        ),
    ),
}

# (check name, index into PAIRS[sample], search radius in um)
FIELD_OF_VIEW_CHECKS = {
    "brass": (("brass: AFM field of view", 1, 14),),
    "polymer": (("polymer: FIRE field of view", 1, 9),),
    "wire": (("wire: AFM 'labelled 60 um' field of view", 2, 30), ("wire: AFM 20 um field of view", 0, 25)),
}


def _rounded(value):
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 5) if np.isfinite(value) else None
    return value


def registration_row(pair: Pair, result: dict) -> dict:
    """One row of ``results/registration.json`` from a :func:`register` result."""
    similarity = result["similarity"]
    fitted = "preferred" in similarity
    if fitted and similarity["preferred"]:
        transform = {
            "shift_um": list(similarity["t_um"]),
            "scale": similarity["scale"],
            "rot_deg": similarity["rot_deg"],
            "center": list(similarity["pivot_um"]),
        }
    else:
        transform = {"shift_um": list(result["offset_um"]), "scale": 1.0, "rot_deg": 0.0, "center": None}
    keys = ("t_um", "scale", "rot_deg", "pivot_um", "cov", "preferred")
    return _rounded(
        {
            "pair": pair.name,
            "fixed": pair.fixed.label,
            "moving": pair.moving.label,
            "offset_um": result["offset_um"],
            "cov_um2": result["cov_um2"],
            "sigma_um": result["sigma_um"],
            "ncc_registered": result["ncc_registered"],
            "ncc_nominal": result["ncc_nominal"],
            "trust": result["trust"],
            "similarity": {k: similarity[k] for k in keys} if fitted else None,
            "transform": transform,
        }
    )


def run_registration(sample: str) -> list[dict]:
    """Register every channel pair of a sample; rows in the ``results/registration.json`` schema."""
    rows = []
    for pair in PAIRS[sample]:
        fixed, fixed_extent = pair.fixed.load(sample)
        moving, moving_extent = pair.moving.load(sample)
        result = register(
            fixed,
            fixed_extent,
            moving,
            moving_extent,
            search_um=pair.search_um,
            coarse_px_um=pair.coarse_px_um,
            fine_px_um=pair.fine_px_um,
            prep_fixed=pair.prep_fixed,
            prep_moving=pair.prep_moving,
        )
        rows.append(registration_row(pair, result))
    return rows


def run_field_of_view_checks(sample: str) -> list[dict]:
    """Field-of-view checks of a sample's registered channels (see :func:`field_of_view_check`)."""
    out = []
    for name, index, search_um in FIELD_OF_VIEW_CHECKS[sample]:
        pair = PAIRS[sample][index]
        fixed, fixed_extent = pair.fixed.load(sample)
        moving, moving_extent = pair.moving.load(sample)
        result = field_of_view_check(
            fixed,
            fixed_extent,
            moving,
            moving_extent,
            search_um=search_um,
            coarse_px_um=max(pair.coarse_px_um, 0.25),
            prep_fixed=pair.prep_fixed,
            prep_moving=pair.prep_moving,
        )
        out.append({"name": name, "moving": pair.moving.label, **_rounded(result)})
    return out
