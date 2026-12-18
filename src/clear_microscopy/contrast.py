"""Explaining the contrast: is a bright or dark feature caused by composition, by surface relief, or by both?

Cause model. On the electron-image grid, each channel (SE, BSD sum, BSD slope signals) is regressed on independently
measured causes, all brought to one common resolution so that a blurry EDS map is not penalised against a sharp AFM:

    material            EDS composition, or FIRE stiffness and adhesion where EDS is chemically blind (polymer)
    relief: slope       AFM slopes and slope magnitude (detector shading, SE tilt yield)
    relief: shape       high-passed AFM height and curvature (pits, ridges, the SE edge effect)
    material x relief   material times slope magnitude (BSD signal ~ eta(Z) g(slope): genuinely both)

The model is additive in these groups, so a feature's contrast against its surrounding ring splits exactly into
per-group terms. Label probabilities come from repeating the fit under registration-posterior draws and a spatial
block bootstrap. Channel evidence weights are Shapley values of the explained variance over the four groups.

Scorecard. Segmentations are scored against a channel not used to make them (polarity fixed by physics in advance),
with the package's own coordinates and with our registration. Signal support measures how well each channel alone
predicts each conclusion (phase or relief), as out-of-fold AUC or R^2 over spatial scales.
"""

from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import rankdata
from skimage.filters import apply_hysteresis_threshold, threshold_otsu

from . import stacks
from .data import fill_nan, load

COMMON_SIGMA_UM = 0.25  # Gaussian sigma every channel is brought to before attribution
GROUPS = ("material", "relief: slope", "relief: shape", "material x relief")
LABELS = ("composition", "relief", "both", "unexplained")

SCALES_UM = (0.1, 0.25, 0.5, 1.0, 2.0)
BRASS_ALPHA_MAX = (0.284 + 0.357) / 2  # midpoint of the two phases' Zn/(Cu+Zn)
SEGMENT_SIGMA_UM = 0.25
BLOCK_UM = 4.0
MAX_PIXELS = 60_000


def blur(array, pixel_um: float, sigma_um: float = COMMON_SIGMA_UM):
    """Gaussian blur after filling NaN with the nearest finite value."""
    return ndimage.gaussian_filter(fill_nan(array), sigma_um / pixel_um)


def cause_maps(material: dict, height_um, pixel_um: float, sigma_um: float = COMMON_SIGMA_UM, shape_um: float = 2.0):
    """Explanatory maps per cause group, ``{group: {name: map}}``, at the common resolution."""
    h = blur(height_um, pixel_um, sigma_um)
    gy, gx = np.gradient(h, pixel_um)
    slope = np.hypot(gx, gy)
    materials = {name: blur(v, pixel_um, sigma_um) for name, v in material.items()}
    slope_z = (slope - slope.mean()) / (slope.std() + 1e-12)
    return {
        "material": materials,
        "relief: slope": {"dh/dx": gx, "dh/dy": gy, "|grad h|": slope, "|grad h|^2": slope**2},
        "relief: shape": {
            "height (high-pass)": h - ndimage.gaussian_filter(h, shape_um / pixel_um),
            "curvature": ndimage.laplace(h) / pixel_um**2,
        },
        "material x relief": {
            f"{name} x |grad h|": (v - v.mean()) / (v.std() + 1e-12) * slope_z for name, v in materials.items()
        },
    }


class ContrastModel:
    """Ridge regression of a standardised channel on standardised cause maps, additive by group."""

    def __init__(self, alpha: float = 1e-3, groups=GROUPS):
        self.alpha = alpha
        self.groups = groups

    def fit(self, channel, causes: dict, mask, rows=None) -> ContrastModel:
        """Fit on the pixels in ``mask``; ``rows`` optionally resamples them (bootstrap)."""
        self.names = [(g, n) for g in self.groups for n in causes[g]]
        X = np.stack([causes[g][n][mask] for g, n in self.names], 1)
        y = channel[mask]
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12
        self.y_mu, self.y_sd = y.mean(), y.std() + 1e-12
        Xs, ys = (X - self.mu) / self.sd, (y - self.y_mu) / self.y_sd
        if rows is not None:
            Xs, ys = Xs[rows], ys[rows]
        self.w = np.linalg.solve(Xs.T @ Xs + self.alpha * len(ys) * np.eye(Xs.shape[1]), Xs.T @ ys)
        return self

    def contributions(self, causes: dict) -> dict:
        """Per-group contribution maps in units of the channel's standard deviation (they sum to the prediction)."""
        out = {g: 0.0 for g in self.groups}
        for (g, n), w, mu, sd in zip(self.names, self.w, self.mu, self.sd, strict=True):
            out[g] = out[g] + w * (causes[g][n] - mu) / sd
        return out

    def standardise(self, channel):
        return (channel - self.y_mu) / self.y_sd


def evidence_weights(channel, causes: dict, mask, n_pixels: int = 60_000, seed: int = 0) -> dict:
    """Shapley values of the explained variance over the cause groups (exact over all subsets), plus the total R^2."""
    rng = np.random.default_rng(seed)
    index = np.flatnonzero(mask.ravel())
    index = rng.choice(index, min(n_pixels, len(index)), replace=False)
    y = channel.ravel()[index]
    y = (y - y.mean()) / (y.std() + 1e-12)
    columns = {g: np.stack([v.ravel()[index] for v in causes[g].values()], 1) for g in GROUPS}
    columns = {g: (c - c.mean(0)) / (c.std(0) + 1e-12) for g, c in columns.items()}

    def r2(subset):
        if not subset:
            return 0.0
        X = np.concatenate([columns[g] for g in subset], 1)
        w = np.linalg.lstsq(X, y, rcond=None)[0]
        return float(1 - np.var(y - X @ w))

    n = len(GROUPS)
    weights = {}
    for g in GROUPS:
        others = [o for o in GROUPS if o != g]
        weights[g] = sum(
            factorial(k) * factorial(n - k - 1) / factorial(n) * (r2([*subset, g]) - r2(list(subset)))
            for k in range(n)
            for subset in combinations(others, k)
        )
    weights["total R2"] = r2(list(GROUPS))
    return weights


def block_ids(shape, pixel_um: float, block_um: float = 2.0):
    """Spatial block index of every pixel, for block bootstrap and block cross-validation."""
    b = max(1, int(round(block_um / pixel_um)))
    rows, cols = np.indices(shape)
    return (rows // b) * (shape[1] // b + 1) + (cols // b)


def cross_validated_r2(channel, causes, mask, pixel_um, folds: int = 4, block_um: float = 4.0, seed: int = 0):
    """Out-of-sample R^2 of the cause model with spatial-block folds."""
    rng = np.random.default_rng(seed)
    block = block_ids(mask.shape, pixel_um, block_um)[mask]
    unique = np.unique(block)
    fold = rng.integers(0, folds, len(unique))[np.searchsorted(unique, block)]
    y = channel[mask]
    predicted = np.zeros(mask.sum())
    model = ContrastModel()
    for k in range(folds):
        train = np.zeros(mask.shape, bool)
        train[mask] = fold != k
        model.fit(channel, causes, train)
        p = sum(model.contributions(causes).values())[mask] * model.y_sd + model.y_mu
        predicted[fold == k] = p[fold == k]
    return float(1 - np.var(y - predicted) / np.var(y))


def detect_features(
    channel, pixel_um, lo_um=0.15, hi_um=2.5, z_seed=3.0, z_grow=2.0, min_area_um2=0.15, max_features=400, valid=None
):
    """Bright and dark features: band-pass, robust z-score, hysteresis threshold, connected components.

    Returns the label image and a list of features (id, polarity, area_um2, peak_z, row, col).
    """
    filled = fill_nan(channel)
    band = ndimage.gaussian_filter(filled, lo_um / pixel_um) - ndimage.gaussian_filter(filled, hi_um / pixel_um)
    mask = np.isfinite(channel) if valid is None else valid & np.isfinite(channel)
    median = np.median(band[mask])
    z = (band - median) / (1.4826 * np.median(np.abs(band[mask] - median)) + 1e-12)
    labels = np.zeros(channel.shape, np.int32)
    features = []
    for polarity in (1, -1):
        regions, n = ndimage.label(apply_hysteresis_threshold(np.where(mask, polarity * z, 0), z_grow, z_seed))
        if n == 0:
            continue
        index = np.arange(1, n + 1)
        areas = ndimage.sum(np.ones_like(regions), regions, index) * pixel_um**2
        peaks = ndimage.maximum(polarity * z, regions, index)
        centres = ndimage.center_of_mass(np.ones_like(regions), regions, index)
        border = set(np.unique(np.r_[regions[0], regions[-1], regions[:, 0], regions[:, -1]])) - {0}
        for i, area, peak, centre in zip(index, areas, peaks, centres, strict=True):
            if area < min_area_um2 or i in border:
                continue
            fid = len(features) + 1
            labels[regions == i] = fid
            features.append(
                {
                    "id": fid,
                    "polarity": "bright" if polarity > 0 else "dark",
                    "area_um2": float(area),
                    "peak_z": float(peak),
                    "row": float(centre[0]),
                    "col": float(centre[1]),
                }
            )
    if len(features) > max_features:  # keep the most salient
        keep = sorted(features, key=lambda f: -f["peak_z"] * np.sqrt(f["area_um2"]))[:max_features]
        ids = [f["id"] for f in keep]
        labels[~np.isin(labels, ids)] = 0
        features = [f for f in features if f["id"] in set(ids)]
    return labels, features


def feature_rings(labels, pixel_um: float, ring_um: float = 0.6) -> dict:
    """Flat pixel indices of each feature and of a surrounding ring that excludes every feature."""
    any_feature = labels > 0
    pad = int(np.ceil(ring_um / pixel_um)) + 1
    out = {}
    for i, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        r0, r1 = max(0, box[0].start - pad), min(labels.shape[0], box[0].stop + pad)
        c0, c1 = max(0, box[1].start - pad), min(labels.shape[1], box[1].stop + pad)
        inside = labels[r0:r1, c0:c1] == i
        ring = ndimage.binary_dilation(inside, iterations=pad - 1) & ~any_feature[r0:r1, c0:c1]
        rf, cf = np.nonzero(inside)
        rr, cr = np.nonzero(ring)
        out[i] = ((rf + r0) * labels.shape[1] + cf + c0, (rr + r0) * labels.shape[1] + cr + c0)
    return out


def decompose(channel_std, contributions: dict, rings: dict) -> dict:
    """Per feature: observed contrast (feature minus ring, in channel s.d.) and each group's share of it."""
    flat = channel_std.ravel()
    parts = {g: np.asarray(v).ravel() for g, v in contributions.items()}
    out = {}
    for i, (feature, ring) in rings.items():
        if len(ring) < 5:
            continue
        out[i] = {"contrast": float(flat[feature].mean() - flat[ring].mean())}
        out[i].update({g: float(v[feature].mean() - v[ring].mean()) for g, v in parts.items()})
    return out


def label_from_shares(contrast: float, parts: dict, unexplained_frac=0.5, composition_hi=0.7, composition_lo=0.3):
    """The label implied by the shares of a feature's contrast carried by composition and by relief."""
    shares = {g: parts[g] / contrast if abs(contrast) > 1e-9 else 0.0 for g in parts}
    composition = shares.get("material", 0) + 0.5 * shares.get("material x relief", 0)
    relief = shares.get("relief: slope", 0) + shares.get("relief: shape", 0) + 0.5 * shares.get("material x relief", 0)
    if composition + relief < unexplained_frac:
        label = "unexplained"
    else:
        c, r = max(composition, 0.0), max(relief, 0.0)
        fraction = c / (c + r) if c + r > 0 else 0.5
        label = "composition" if fraction >= composition_hi else "relief" if fraction <= composition_lo else "both"
    return label, {"composition_share": composition, "relief_share": relief, "explained": composition + relief}


def explain(
    stack: stacks.Stack,
    channel_name: str,
    n_draws: int = 24,
    seed: int = 0,
    min_cover: float = 0.9,
    block_um: float = 2.0,
    sigma_um: float = COMMON_SIGMA_UM,
) -> dict:
    """Explain every detected feature of one electron-image channel, with every map brought to ``sigma_um``.

    Returns the feature table (with label probabilities and composition / relief shares), the feature label image,
    the channel evidence weights (Shapley R^2 by group) and the cross-validated R^2 of the cause model.
    """
    rng = np.random.default_rng(seed)
    px, raw = stack.pixel_um, stack.electron[channel_name]
    channel = blur(raw, px, sigma_um)
    erosion = int(np.ceil(3 * sigma_um / px)) + 2
    mask = ndimage.binary_erosion(stack.covered, iterations=erosion) & np.isfinite(raw)
    labels, features = detect_features(raw, px, valid=np.isfinite(raw))
    rings = feature_rings(labels, px)
    cover = {i: float(np.mean(mask.ravel()[np.r_[f, r]])) for i, (f, r) in rings.items()}
    usable = {i: r for i, r in rings.items() if cover[i] >= min_cover}

    causes = cause_maps(stack.material, stack.height_um, px, sigma_um)
    model = ContrastModel().fit(channel, causes, mask)
    point = decompose(model.standardise(channel), model.contributions(causes), usable)

    block = block_ids(mask.shape, px, block_um)[mask]
    unique = np.unique(block)
    draws = {i: [] for i in usable}
    for k in range(n_draws):
        material, height = (
            stack.redraw(rng) if stack.redraw is not None and k > 0 else (stack.material, stack.height_um)
        )
        causes_k = cause_maps(material, height, px, sigma_um)
        valid_k = mask & np.isfinite(height) & np.all([np.isfinite(v) for v in material.values()], axis=0)
        counts = np.bincount(np.searchsorted(unique, rng.choice(unique, len(unique))), minlength=len(unique))
        rows = np.repeat(np.arange(mask.sum()), counts[np.searchsorted(unique, block)])
        rows = rows[valid_k[mask][rows]]
        model_k = ContrastModel().fit(channel, causes_k, mask, rows=rows)
        for i, d in decompose(model_k.standardise(channel), model_k.contributions(causes_k), usable).items():
            draws[i].append(label_from_shares(d["contrast"], {g: d[g] for g in GROUPS}))

    table = []
    for f in features:
        i = f["id"]
        row = dict(
            f,
            x_um=stack.extent[0] + f["col"] * px,
            y_um=stack.extent[2] + f["row"] * px,
            evidence_cover=cover.get(i, 0.0),
        )
        if i not in usable:
            table.append(dict(row, label="missing evidence", p_label=np.nan))
            continue
        labels_k = [d[0] for d in draws[i]]
        p = {name: labels_k.count(name) / len(labels_k) for name in LABELS}
        best = max(p, key=p.get)
        _, shares = label_from_shares(point[i]["contrast"], {g: point[i][g] for g in GROUPS})
        table.append(
            dict(
                row,
                contrast_sd=point[i]["contrast"],
                label=best,
                p_label=p[best],
                **{f"p_{name}": p[name] for name in LABELS},
                **shares,
            )
        )
    return {
        "features": pd.DataFrame(table),
        "labels": labels,
        "evidence_weights": evidence_weights(channel, causes, mask),
        "cv_r2": cross_validated_r2(channel, causes, mask, px),
    }


def _toy_detector(z, height, pixel_um, rng=None, noise=0.0):
    """Toy detector physics: SE ~ 1 + 3 tilt^2 - edge(curvature) + 0.02 Z; BSD sum ~ eta(Z) (1 - 2 tilt^2)."""
    h = ndimage.gaussian_filter(height, 1)
    gy, gx = np.gradient(h, pixel_um)
    tilt2 = gx**2 + gy**2
    eta = 1 + 0.08 * ndimage.gaussian_filter(z, 1)
    n1 = noise * rng.standard_normal(z.shape) if noise else 0.0
    n2 = 0.5 * noise * rng.standard_normal(z.shape) if noise else 0.0
    se = 1 + 3.0 * tilt2 - 0.002 * ndimage.laplace(h) / pixel_um**2 + 0.02 * z + n1
    return {"SE": se, "BSD sum": eta * (1 - 2.0 * tilt2) + n2}


def synthetic_scene(n: int = 320, pixel_um: float = 0.05, seed: int = 0, noise: float = 0.03, mix=(6, 6, 6)):
    """A sample with known causes: composition-only discs, relief-only bumps and pits, and raised composition steps.

    ``mix`` gives the number of composition-only, relief-only and combined features.

    Returns the stack and, per channel, the noise-free channel simulated with composition only and with relief only:
    the ground truth of where each feature's contrast comes from in that channel.
    """
    rng = np.random.default_rng(seed)
    y, x = np.indices((n, n)) * pixel_um
    z, height = np.zeros((n, n)), np.zeros((n, n))
    kinds = ["composition"] * mix[0] + ["relief"] * mix[1] + ["both"] * mix[2]
    rng.shuffle(kinds)
    centres = []
    while len(centres) < len(kinds):
        c = rng.uniform(1.5, n * pixel_um - 1.5, 2)
        if all(np.hypot(*(c - d)) > 2.6 for d in centres):
            centres.append(c)
    for kind, (cy, cx) in zip(kinds, centres, strict=True):
        radius = rng.uniform(0.5, 0.9)
        if kind in ("composition", "both"):
            z += np.where(np.hypot(y - cy, x - cx) < radius, rng.choice([-1, 1]), 0)
        if kind in ("relief", "both"):
            sigma = 0.6 * radius
            height += rng.choice([-1, 1]) * 0.08 * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * sigma**2))
    height += 0.004 * rng.standard_normal((n, n))
    electron = _toy_detector(z, height, pixel_um, rng, noise)
    composition_only = _toy_detector(z, np.zeros_like(height), pixel_um)
    relief_only = _toy_detector(np.zeros_like(z), height, pixel_um)
    eds_map = ndimage.gaussian_filter(z.astype(float), 0.4 / pixel_um) + 0.05 * rng.standard_normal((n, n))
    afm = height + 0.002 * rng.standard_normal((n, n))
    extent = (0.0, (n - 1) * pixel_um, 0.0, (n - 1) * pixel_um)
    stack = stacks.Stack("synthetic", pixel_um, extent, (n, n), electron, {"EDS Z": eds_map}, afm)
    return stack, {k: (composition_only[k], relief_only[k]) for k in electron}


def oracle_labels(result: dict, oracle_pair, pixel_um: float) -> pd.DataFrame:
    """True label of each explained feature from the composition-only and relief-only channels."""
    composition, relief = (blur(a, pixel_um) for a in oracle_pair)
    rings = feature_rings(result["labels"], pixel_um)
    rows = []
    for r in result["features"].itertuples():
        if r.label == "missing evidence" or r.id not in rings:
            continue
        feature, ring = rings[r.id]
        dc = composition.ravel()[feature].mean() - composition.ravel()[ring].mean()
        dr = relief.ravel()[feature].mean() - relief.ravel()[ring].mean()
        truth, shares = label_from_shares(dc + dr, {"material": dc, "relief: slope": dr})
        rows.append({"id": r.id, "truth": truth, "label": r.label, "p_label": r.p_label})
    return pd.DataFrame(rows)


def smooth(array, pixel_um: float, sigma_um: float):
    """NaN-aware Gaussian smoothing (normalised convolution); NaN where there was no data."""
    finite = np.isfinite(array)
    s = max(sigma_um / pixel_um, 0.5)
    num = ndimage.gaussian_filter(np.where(finite, array, 0.0), s)
    den = ndimage.gaussian_filter(finite.astype(float), s)
    out = num / np.maximum(den, 1e-9)
    out[~finite] = np.nan
    return out


def gradient_magnitude(array, pixel_um: float):
    gy, gx = np.gradient(fill_nan(array), pixel_um)
    out = np.hypot(gx, gy)
    out[~np.isfinite(array)] = np.nan
    return out


def otsu(values) -> float:
    return float(threshold_otsu(values[np.isfinite(values)]))


def auc(score, label) -> float:
    """Rank AUC of a continuous score for a binary label (0.5 = no information)."""
    label = np.asarray(label, bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    return float((rankdata(score)[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def iou(a, b) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else np.nan


def blocks(shape, pixel_um: float, block_um: float = BLOCK_UM):
    b = max(int(round(block_um / pixel_um)), 1)
    rows, cols = np.indices(shape)
    return (rows // b) * 1000 + (cols // b)


def channel_features(channel, pixel_um: float, sigma_um: float) -> list:
    """Smoothed value, its square about the median (an intermediate grey level can mark a class) and gradient
    magnitude; for the BSD slope pair, both signals and their magnitude."""
    if isinstance(channel, tuple):
        sx, sy = (smooth(c, pixel_um, sigma_um) for c in channel)
        return [sx, sy, np.hypot(sx, sy)]
    v = smooth(channel, pixel_um, sigma_um)
    return [v, (v - np.nanmedian(v)) ** 2, gradient_magnitude(v, pixel_um)]


def _score(predicted, reference, kind):
    if kind == "binary":
        return auc(predicted, reference > 0.5)
    sst = np.sum((reference - reference.mean()) ** 2)
    return float(1 - np.sum((reference - predicted) ** 2) / sst) if sst > 0 else np.nan


def cv_score(features, reference, mask, block_id, kind: str, folds: int = 4, seed: int = 0):
    """Out-of-fold AUC (``kind="binary"``) or R^2 (``"continuous"``) of least squares on the features.

    Returns the score, its standard deviation across folds and the number of pixels scored.
    """
    use = mask & np.isfinite(reference)
    for f in features:
        use &= np.isfinite(f)
    index = np.flatnonzero(use)
    if len(index) < 200:
        return np.nan, np.nan, len(index)
    rng = np.random.default_rng(seed)
    if len(index) > MAX_PIXELS:
        index = rng.choice(index, MAX_PIXELS, replace=False)
    X = np.column_stack([f.ravel()[index] for f in features])
    y = reference.ravel()[index].astype(float)
    block = block_id.ravel()[index]
    unique = np.unique(block)
    fold = (rng.permutation(len(unique)) % folds)[np.searchsorted(unique, block)]
    predicted = np.full(len(y), np.nan)
    per_fold = []
    for k in range(folds):
        train, test = fold != k, fold == k
        if test.sum() < 20 or train.sum() < 50:
            continue
        mu, sd = X[train].mean(0), X[train].std(0) + 1e-12
        w = np.linalg.lstsq(np.column_stack([np.ones(train.sum()), (X[train] - mu) / sd]), y[train], rcond=None)[0]
        predicted[test] = np.column_stack([np.ones(test.sum()), (X[test] - mu) / sd]) @ w
        per_fold.append(_score(predicted[test], y[test], kind))
    ok = np.isfinite(predicted)
    return _score(predicted[ok], y[ok], kind), float(np.nanstd(per_fold)), int(ok.sum())


def conclusions(stack: stacks.Stack) -> dict:
    """``{conclusion: (kind, reference builder f(scale) -> map, mask, {channel: data})}`` for one sample.

    Phase references: brass alpha from EDS; polymer LDPE as the soft phase by Otsu on FIRE stiffness; wire Nb bundles by
    Otsu on the Nb map. Relief reference: AFM slope magnitude at the same scale.
    """
    px, e, m, h = stack.pixel_um, stack.electron, stack.material, stack.height_um

    def relief(scale_um):
        return gradient_magnitude(smooth(h, px, scale_um), px)

    def binary(condition, source):
        out = condition.astype(float)
        out[~np.isfinite(source)] = np.nan
        return out

    has_height = np.isfinite(h)
    if stack.sample == "brass":
        ratio = m["EDS Zn/(Cu+Zn)"]
        alpha = binary(ratio < BRASS_ALPHA_MAX, ratio)
        pair = (e["BSD x-slope"], e["BSD y-slope"])
        return {
            "Phase (alpha vs beta)": (
                "binary",
                lambda s: alpha,
                np.isfinite(alpha),
                {"SE": e["SE"], "BSD sum": e["BSD sum"], "BSD slopes": pair, "AFM height": h},
            ),
            "Surface relief": (
                "continuous",
                relief,
                has_height,
                {"SE": e["SE"], "BSD sum": e["BSD sum"], "BSD slopes": pair, "EDS Zn/(Cu+Zn)": ratio},
            ),
        }
    if stack.sample == "polymer":
        stiffness = m["FIRE log-stiffness"]
        ldpe = binary(stiffness < otsu(stiffness), stiffness)
        pair = (e["BSD x-slope"], e["BSD y-slope"])
        return {
            "Domain (LDPE vs PS)": (
                "binary",
                lambda s: ldpe,
                np.isfinite(ldpe),
                {
                    "SE 7.5 kV": e["SE 7.5 kV"],
                    "BSD sum": e["BSD sum"],
                    "BSD slopes": pair,
                    "FIRE adhesion": m["FIRE adhesion"],
                    "AFM height": h,
                },
            ),
            "Surface relief": (
                "continuous",
                relief,
                has_height,
                {
                    "SE 7.5 kV": e["SE 7.5 kV"],
                    "BSD sum": e["BSD sum"],
                    "BSD slopes": pair,
                    "FIRE log-stiffness": stiffness,
                },
            ),
        }
    niobium = m["EDS Nb"]
    bundle = binary(niobium > otsu(niobium), niobium)
    return {
        "Phase (Nb bundles vs Cu)": (
            "binary",
            lambda s: bundle,
            np.isfinite(bundle),
            {"SE": e["SE"], "EDS Cu": m["EDS Cu"], "EDS Sn": m["EDS Sn"], "AFM height": h},
        ),
        "Surface relief": ("continuous", relief, has_height, {"SE": e["SE"], "EDS Nb": niobium}),
    }


def signal_support(stack: stacks.Stack, scales_um=SCALES_UM) -> list:
    """Out-of-fold evidence of every channel for every conclusion, over smoothing scales."""
    rows = []
    for conclusion, (kind, reference_at, mask, channels) in conclusions(stack).items():
        for scale in scales_um:
            if scale < 1.5 * stack.pixel_um:
                continue
            # blocks at least three smoothing widths across, so no information leaks between folds
            block_id = blocks(stack.shape, stack.pixel_um, max(BLOCK_UM, 3 * scale))
            reference = reference_at(scale)
            for name, channel in channels.items():
                features = channel_features(channel, stack.pixel_um, scale)
                score, fold_sd, n = cv_score(features, reference, mask, block_id, kind)
                rows.append(
                    {
                        "sample": stack.sample,
                        "conclusion": conclusion,
                        "channel": name,
                        "scale_um": scale,
                        "kind": kind,
                        "metric": "AUC" if kind == "binary" else "R2",
                        "score": score,
                        "fold_sd": fold_sd,
                        "n_px": n,
                    }
                )
    return rows


def wire_overview_support(scales_um=(0.7, 1.4, 2.8, 5.6, 11.2)) -> list:
    """Wire phase on the 700 um overview: SE predicting the Nb-rich pixels of the overview EDS map inside the wire."""
    se = load("wire", "AFM_SEM_EDS/se_700um_1000px.tif")
    niobium = load("wire", "AFM_SEM_EDS/eds_Nb_700um_1000px.tif").data.astype(float)
    px = se.pixel_um
    if niobium.shape != se.shape:
        niobium = ndimage.zoom(niobium, np.array(se.shape) / np.array(niobium.shape), order=1)
    reference = (niobium > otsu(niobium)).astype(float)
    # bundles vs copper is a question about the inside of the wire: keep the wire cross-section (dark disc in SE)
    coarse = smooth(se.data.astype(float), px, 10.0)
    disc, n = ndimage.label(np.nan_to_num(coarse, nan=np.inf) < otsu(coarse))
    if n:
        disc = disc == np.argmax(ndimage.sum(np.ones_like(disc), disc, np.arange(1, n + 1))) + 1
    inside = ndimage.binary_erosion(disc, iterations=int(10 / px))
    rows = []
    for scale in scales_um:
        block_id = blocks(se.shape, px, block_um=max(40.0, 3 * scale))
        features = channel_features(se.data.astype(float), px, scale)
        score, fold_sd, n_px = cv_score(features, reference, inside, block_id, "binary")
        rows.append(
            {
                "sample": "wire",
                "conclusion": "Phase (Nb bundles vs Cu), 700 um overview",
                "channel": "SE",
                "scale_um": scale,
                "kind": "binary",
                "metric": "AUC",
                "score": score,
                "fold_sd": fold_sd,
                "n_px": n_px,
            }
        )
    return rows


def phase_relief(height_um, phase_a, phase_b, sigma_px: float = 1.5) -> dict:
    """How far the pixels where phase ``a`` dominates stand above the rest, and how closely height follows a - b.

    A plane is removed from the height first. The two composition maps (EDS counts) are smoothed by ``sigma_px``
    against counting noise. Returns the height difference (nm), the Pearson r of height with a - b, the fraction of
    pixels where ``a`` dominates, and the number of pixels used.
    """
    from .bsd import pearson, remove_plane

    a = ndimage.gaussian_filter(np.nan_to_num(phase_a), sigma_px) if sigma_px else phase_a
    b = ndimage.gaussian_filter(np.nan_to_num(phase_b), sigma_px) if sigma_px else phase_b
    valid = np.isfinite(height_um) & np.isfinite(phase_a) & np.isfinite(phase_b)
    height = remove_plane(np.where(valid, height_um, np.nan), mask=valid)
    dominant = a > b
    return {
        "difference_nm": float((np.nanmean(height[valid & dominant]) - np.nanmean(height[valid & ~dominant])) * 1e3),
        "r": float(pearson(np.where(valid, height, np.nan), a - b)),
        "fraction_dominant": float(np.mean(dominant[valid])),
        "pixels": int(valid.sum()),
    }


def shipped_stack(sample: str) -> stacks.Stack:
    """The stack with every channel placed by the package's own coordinates (no registration)."""
    return stacks.build(sample, registered=False)


def _boundary_um(segmented, reference, pixel_um, valid):
    """Mean symmetric distance between the boundaries of two masks (um)."""

    def edge(mask):
        return mask & ~ndimage.binary_erosion(mask)

    ea, eb = edge(segmented) & valid, edge(reference) & valid
    if ea.sum() == 0 or eb.sum() == 0:
        return np.nan
    da = ndimage.distance_transform_edt(~eb)[ea]
    db = ndimage.distance_transform_edt(~ea)[eb]
    return float((da.mean() + db.mean()) / 2 * pixel_um)


def segment_scores(stack: stacks.Stack) -> dict:
    """Segmentations scored against an independent channel; thresholds and polarities are fixed in advance."""
    px, e, m, h = stack.pixel_um, stack.electron, stack.material, stack.height_um
    out = {}
    if stack.sample == "brass":
        ratio = m["EDS Zn/(Cu+Zn)"]
        alpha, valid = ratio < BRASS_ALPHA_MAX, np.isfinite(ratio)
        for name, channel in (("BSD sum, 2 um", e["BSD sum"]), ("SE, 2 um", e["SE"])):
            v = smooth(channel, px, 2.0)
            ok = valid & np.isfinite(v)
            # alpha (less Zn, lower mean Z) is darker. A 0.35% contrast has no Otsu valley, so the threshold is the
            # alpha area fraction of the survey EDS map: one number, no spatial information.
            segmented = v < np.nanpercentile(v[ok], 100 * alpha[ok].mean())
            out[f"alpha phase from {name}"] = {"auc": auc(-v[ok], alpha[ok]), "iou": iou(segmented & ok, alpha & ok)}
        slope = gradient_magnitude(smooth(h, px, SEGMENT_SIGMA_UM), px)
        has_height = np.isfinite(slope)
        steep = slope > np.nanpercentile(slope, 75)  # steepest quarter of the surface (AFM)
        bsd_slope = np.hypot(
            smooth(e["BSD x-slope"], px, SEGMENT_SIGMA_UM), smooth(e["BSD y-slope"], px, SEGMENT_SIGMA_UM)
        )
        se_edges = gradient_magnitude(smooth(e["SE"], px, SEGMENT_SIGMA_UM), px)
        for name, v in (("BSD slope magnitude", bsd_slope), ("SE edges", se_edges)):
            ok = has_height & np.isfinite(v)
            segmented = v > np.nanpercentile(v[ok], 75)  # the same quarter, so IoU compares like with like
            out[f"steep relief from {name}"] = {"auc": auc(v[ok], steep[ok]), "iou": iou(segmented & ok, steep & ok)}
    elif stack.sample == "polymer":
        stiffness = m["FIRE log-stiffness"]
        valid = np.isfinite(stiffness)
        ldpe = stiffness < otsu(stiffness)
        for name in ("BSD sum", "SE 7.5 kV"):
            v = smooth(e[name], px, SEGMENT_SIGMA_UM)
            ok = valid & np.isfinite(v)
            segmented = v < otsu(v[ok])  # LDPE is darker (lower mean Z)
            domains, n = ndimage.label(ldpe & ok)
            index = np.arange(1, n + 1)
            large = ndimage.sum(np.ones_like(domains), domains, index) * px**2 >= 0.5
            found = ndimage.mean((segmented & ok).astype(float), domains, index) >= 0.5
            out[f"LDPE domains from {name}"] = {
                "auc": auc(-v[ok], ldpe[ok]),
                "iou": iou(segmented & ok, ldpe & ok),
                "domain_recall": float(found[large].mean()) if large.any() else np.nan,
                "n_domains": int(large.sum()),
            }
    else:
        niobium = m["EDS Nb"]
        bundle, valid = niobium > otsu(niobium), np.isfinite(niobium)
        v = smooth(e["SE"], px, SEGMENT_SIGMA_UM)
        ok = valid & np.isfinite(v)
        segmented = v > otsu(v[ok])  # Nb (Z = 41) is brighter than Cu (Z = 29)
        out["Nb bundles from SE"] = {
            "auc": auc(v[ok], bundle[ok]),
            "iou": iou(segmented & ok, bundle & ok),
            "boundary_um": _boundary_um(segmented & ok, bundle & ok, px, ok),
        }
    return out


def segmentation_scorecard(sample: str, n_draws: int = 20, seed: int = 0) -> list:
    """Segmentation scores with the package coordinates, with our registration, and a 95% interval over draws
    from the registration posterior."""
    shipped = segment_scores(shipped_stack(sample))
    stack = stacks.build(sample)
    registered = segment_scores(stack)
    rng = np.random.default_rng(seed)
    draws = [segment_scores(stack.with_evidence(*stack.redraw(rng))) for _ in range(n_draws)]
    rows = []
    for task, metrics in registered.items():
        counts = {k: v for k, v in metrics.items() if k.startswith("n_")}
        for metric, value in metrics.items():
            if metric.startswith("n_"):
                continue
            values = np.array([d[task][metric] for d in draws], float)
            interval = [float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5))]
            rows.append(
                {
                    "sample": sample,
                    "task": task,
                    "metric": metric,
                    "as_shipped": shipped[task][metric],
                    "registered": value,
                    "ci95": interval,
                    **counts,
                }
            )
    return rows


def feature_profiles(stack: stacks.Stack, labels, sigma_um: float = COMMON_SIGMA_UM) -> pd.DataFrame:
    """How every channel behaves on each feature (feature minus its surrounding ring): electron channels and
    material maps in units of their own standard deviation, AFM height in nm."""
    px = stack.pixel_um
    channels = {}
    for name, value in stack.electron.items():
        smoothed = blur(value, px, sigma_um)
        channels[f"{name} (sd)"] = (smoothed - smoothed.mean()) / (smoothed.std() + 1e-12)
    for name, value in stack.material.items():
        smoothed = np.where(np.isfinite(value), blur(value, px, sigma_um), np.nan)
        channels[f"{name} (sd)"] = (smoothed - np.nanmean(smoothed)) / (np.nanstd(smoothed) + 1e-12)
    channels["height (nm)"] = np.where(np.isfinite(stack.height_um), blur(stack.height_um, px, sigma_um), np.nan) * 1e3
    rows = []
    for feature_id, (inside, ring) in feature_rings(labels, px).items():
        row = {"id": feature_id}
        for name, values in channels.items():
            a, b = values.ravel()[inside], values.ravel()[ring]
            row[name] = (
                float(np.nanmean(a) - np.nanmean(b)) if np.isfinite(a).any() and np.isfinite(b).any() else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def feature_table(stack: stacks.Stack, channel_name: str) -> pd.DataFrame:
    """Features detected in one electron channel (the same detection as :func:`explain`), with their positions,
    cross-channel profiles and, where available, the labels saved in ``results/contrast_features.csv``."""
    from .data import RESULTS, pixel_to_world

    raw = stack.electron[channel_name]
    labels, features = detect_features(raw, stack.pixel_um, valid=np.isfinite(raw))
    table = pd.DataFrame(features)
    table["target"] = channel_name
    table["x_um"], table["y_um"] = pixel_to_world(stack.extent, stack.shape, table["row"], table["col"])
    table = table.merge(feature_profiles(stack, labels), on="id", how="left")
    saved = RESULTS / "contrast_features.csv"
    if saved.exists():
        known = pd.read_csv(saved)
        known = known[(known["sample"] == stack.sample) & (known["channel"] == channel_name)][
            ["id", "label", "p_label"]
        ]
        table = table.merge(known, on="id", how="left")
    return table
