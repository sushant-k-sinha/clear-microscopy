"""Requests: what to look for, compiled from cheap survey evidence into candidates with a hidden expensive value.

A request ("find the Cu-rich regions with notable surface relief and recommend where to measure roughness") becomes
a :class:`Universe`: candidate tiles or features that qualify on the survey channels (SE, BSD, EDS), each with
cheap features, a hidden value revealed only by AFM, and the AFM time it would cost. Three requests are built in,
one per sample; :class:`FeatureQuery` compiles an open request over detected features.

The brass request also exists as a problem with two unknowns per tile (:func:`brass_survey_problem`): whether the
tile is Cu-rich, known only roughly from a fast EDS survey, and its roughness, known only after AFM.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import norm

from . import align, bsd, contrast, eds, stacks
from .data import downsample, fill_nan, load

EDS_SPOT_S = 20.0  # targeted EDS on a 2 um tile: about 10 s dwell and 10 s stage move and settle
ZOOM_S = 10.0  # native-resolution frame of a 2 um tile; stage move and focus dominate (dwell time is not stored)
OVERHEAD_S = 60.0  # AFM approach and settle per tile
AFM_LINE = {"brass": (24.0 / 500, 0.5), "polymer": (22.0 / 500, 0.25), "wire": (20.0 / 500, 0.5)}  # um per line, Hz
BRASS_FEATURES = ("sfs_relief", "bsd_slope", "bsd_curvature", "se_texture", "se_edges", "bsd_sum_texture")


@dataclass
class Universe:
    """Candidates for one request: a table with features, a qualification flag and the hidden value ``truth``."""

    sample: str
    request: str
    target: str  # what the hidden value is, with units
    tiles: pd.DataFrame  # id, i, j, x_um, y_um, features, qualifies, truth
    feature_cols: list
    proxy_col: str  # the single obvious cheap proxy, used by the greedy baseline
    tile_um: float
    cost_s: float  # AFM time per candidate
    cost_note: str
    notes: list = field(default_factory=list)
    log_values: bool | None = None  # model log(value); default yes except for signed heights (wire)
    goal: str = "top_k"  # top_k or threshold
    threshold: float | None = None

    @property
    def candidates(self) -> pd.DataFrame:
        """Qualifying candidates whose hidden value is known (the replay set)."""
        t = self.tiles
        return t[t.qualifies & t.truth.notna()].reset_index(drop=True)

    @property
    def use_log(self) -> bool:
        return self.log_values if self.log_values is not None else self.sample != "wire"

    def costs(self, candidates=None):
        """AFM seconds per candidate (a per-row ``cost_s`` column if present, else the universe's tile cost)."""
        c = self.candidates if candidates is None else candidates
        return c.cost_s.to_numpy(float) if "cost_s" in c.columns else np.full(len(c), float(self.cost_s))

    def actions(self, candidates=None) -> list:
        c = self.candidates if candidates is None else candidates
        if "window_um" in c.columns:
            return [f"AFM {w:.1f} um window" for w in c.window_um]
        return [f"AFM {self.tile_um:g} um tile"] * len(c)


def remove_plane(z, mask=None):
    """Subtract the least-squares plane fitted to the finite (and masked) pixels."""
    z = np.asarray(z, dtype=np.float64)
    use = np.isfinite(z) if mask is None else np.isfinite(z) & mask.astype(bool)
    rows, cols = np.mgrid[0 : z.shape[0], 0 : z.shape[1]]
    design = np.stack([cols[use], rows[use], np.ones(use.sum())], 1)
    coef = np.linalg.lstsq(design, z[use], rcond=None)[0]
    return z - (coef[0] * cols + coef[1] * rows + coef[2])


def roughness_nm(height_um, pixel_um: float, highpass_um: float = 1.0) -> float:
    """RMS roughness (nm) after removing a plane and wavelengths longer than ``highpass_um``."""
    h = np.asarray(height_um, dtype=np.float64)
    if not np.isfinite(h).all():
        return np.nan
    h = remove_plane(h)
    h = h - ndimage.gaussian_filter(h, highpass_um / pixel_um / 2.355)
    return float(np.sqrt(np.mean(h**2)) * 1e3)


def _tiles(shape, tile_px):
    for i, r0 in enumerate(range(0, shape[0] - tile_px + 1, tile_px)):
        for j, c0 in enumerate(range(0, shape[1] - tile_px + 1, tile_px)):
            yield i, j, slice(r0, r0 + tile_px), slice(c0, c0 + tile_px)


def _tile_table(stack, tile_um, inside, maps, aggregates, truth, qualifies, min_cover=0.98) -> pd.DataFrame:
    tile_px = int(round(tile_um / stack.pixel_um))
    rows = []
    for i, j, rs, cs in _tiles(stack.shape, tile_px):
        if inside[rs, cs].mean() < min_cover:
            continue
        row = {
            "i": i,
            "j": j,
            "x_um": stack.extent[0] + (cs.start + tile_px / 2) * stack.pixel_um,
            "y_um": stack.extent[2] + (rs.start + tile_px / 2) * stack.pixel_um,
        }
        for name, (source, how) in aggregates.items():
            values = maps[source][rs, cs]
            values = values[np.isfinite(values)]
            row[name] = float(how(values)) if values.size else np.nan
        row["qualifies"] = bool(qualifies(rs, cs))
        row["truth"] = truth(rs, cs)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.insert(0, "id", np.arange(len(table)))
    return table


def _afm_tile_cost(tile_um, line_um, line_hz):
    lines = int(np.ceil(tile_um / line_um))
    return lines / line_hz + OVERHEAD_S, f"{lines} lines at {line_hz} Hz + {OVERHEAD_S:.0f} s approach and settle"


def _p90_minus_median(values):
    return np.percentile(values, 90) - np.median(values)


def _block(array, factor):
    """Block mean repeated back onto the original grid: a coarse survey frame with the same tile layout."""
    if factor <= 1:
        return array
    coarse = downsample(array, factor)
    out = np.full(array.shape, np.nan)
    ny, nx = coarse.shape[0] * factor, coarse.shape[1] * factor
    out[:ny, :nx] = np.repeat(np.repeat(coarse, factor, 0), factor, 1)
    return out


def brass_feature_maps(stack, factor: int = 1) -> dict:
    """The cheap brass maps behind the planner's features, from electron images block-averaged by ``factor``."""
    q = {k: _block(v, factor) for k, v in stack.quadrants.items()}
    se = _block(stack.electron["SE"], factor)
    sfs = _block(downsample(load("brass", "SEM_BSD_AFM/height_shape_from_shading_processed.tif").data, 2), factor)
    sx, sy = bsd.slope_signals(q)
    return {
        "sfs_relief": (sfs - ndimage.gaussian_filter(fill_nan(sfs), 1.0 / stack.pixel_um / 2.355), np.std),
        "bsd_slope": (np.hypot(ndimage.gaussian_filter(sx, 1), ndimage.gaussian_filter(sy, 1)), np.mean),
        "bsd_curvature": (np.abs(ndimage.gaussian_filter(bsd.saddle_signal(q), 1)), np.mean),
        "se_texture": (se, np.std),
        "se_edges": (np.hypot(*np.gradient(ndimage.gaussian_filter(fill_nan(se), 1))), np.mean),
        "bsd_sum_texture": (np.log(bsd.total_signal(q)), np.std),
    }


@lru_cache(maxsize=1)
def _brass_stack():
    return stacks.build("brass")


def brass_request(tile_um: float = 2.0) -> Universe:
    """The brief's example request on brass: Cu-rich tiles ranked by AFM roughness."""
    stack = _brass_stack()
    p_alpha = eds.two_phase_posterior(stack.material["EDS Zn/(Cu+Zn)"])[0]
    feature_maps = brass_feature_maps(stack)
    maps = {name: m for name, (m, _) in feature_maps.items()} | {"p_alpha": p_alpha}
    aggregates = {name: (name, how) for name, (_, how) in feature_maps.items()}
    aggregates["p_cu_rich"] = ("p_alpha", np.mean)
    height = stack.height_um
    table = _tile_table(
        stack,
        tile_um,
        np.isfinite(height) & np.isfinite(p_alpha),
        maps,
        aggregates,
        truth=lambda rs, cs: roughness_nm(height[rs, cs], stack.pixel_um),
        qualifies=lambda rs, cs: np.nanmean(p_alpha[rs, cs]) > 0.5,
    )
    cost, note = _afm_tile_cost(tile_um, *AFM_LINE["brass"])
    return Universe(
        "brass",
        "Find Cu-rich regions with notable surface relief and recommend where to measure roughness",
        "AFM roughness (nm RMS, wavelengths below 1 um)",
        table,
        list(BRASS_FEATURES),
        "sfs_relief",
        tile_um,
        cost,
        note,
        [
            "Cu-rich: mean posterior of the alpha phase above 0.5, from the survey EDS Zn/(Cu+Zn) map.",
            "Cheap features: shape-from-shading relief, BSD slope magnitude, SE texture and edges.",
        ],
    )


def polymer_request(tile_um: float = 2.0) -> Universe:
    """Polymer: tiles holding soft LDPE domains (darker in BSD), ranked by how far the domains protrude (FIRE)."""
    stack = stacks.build("polymer")
    px = stack.pixel_um
    log_sum = ndimage.gaussian_filter(np.log(stack.electron["BSD sum"]), 1.0)
    median = np.median(log_sum)
    domain = log_sum < median - 2.5 * 1.4826 * np.median(np.abs(log_sum - median))
    sfs = downsample(load("polymer", "fine_area/SEM_BSD_AFM/bsd_height_shape_from_shading.tif").data, 2)
    maps = {
        "sfs_hp": sfs - ndimage.gaussian_filter(fill_nan(sfs), 3.0 / px / 2.355),
        "dmag": np.hypot(
            ndimage.gaussian_filter(stack.electron["BSD x-slope"], 1),
            ndimage.gaussian_filter(stack.electron["BSD y-slope"], 1),
        ),
        "sad": np.abs(ndimage.gaussian_filter(bsd.saddle_signal(stack.quadrants), 1)),
        "se": fill_nan(stack.electron["SE 7.5 kV"]),
        "log_sum": log_sum,
        "domain": domain.astype(float),
    }
    aggregates = {
        "sfs_protrusion": ("sfs_hp", _p90_minus_median),
        "bsd_slope": ("dmag", np.mean),
        "bsd_curvature": ("sad", np.mean),
        "se_texture": ("se", np.std),
        "bsd_darkness": ("log_sum", lambda a: np.median(a) - np.percentile(a, 5)),
        "domain_fraction": ("domain", np.mean),
    }
    height = stack.height_um

    def truth(rs, cs):
        h, d = height[rs, cs], domain[rs, cs]
        if d.sum() < 10 or (~d).sum() < 10:
            return np.nan
        return float((np.nanpercentile(h[d], 90) - np.nanmedian(h[~d])) * 1e3)

    table = _tile_table(
        stack,
        tile_um,
        np.isfinite(height),
        maps,
        aggregates,
        truth,
        qualifies=lambda rs, cs: domain[rs, cs].mean() > 0.03,
    )
    cost, note = _afm_tile_cost(tile_um, *AFM_LINE["polymer"])
    return Universe(
        "polymer",
        "Find the soft polymer domains that protrude most and measure their height",
        "domain protrusion above the matrix (nm, FIRE topography)",
        table,
        list(aggregates),
        "sfs_protrusion",
        tile_um,
        cost,
        note,
        [
            "Domains located from the BSD sum (lower mean Z); FIRE stays hidden until measured.",
            "Cost uses the FIRE line rate (0.25 Hz).",
        ],
    )


def wire_request(tile_um: float = 2.0) -> Universe:
    """Wire: Nb-rich tiles (EDS) ranked by how far the bundle stands above the surrounding Cu (AFM); no BSD exists."""
    from skimage.filters import threshold_otsu

    stack = stacks.build("wire")
    px = stack.pixel_um
    nb = ndimage.gaussian_filter(fill_nan(stack.material["EDS Nb"]), 0.3 / px)
    nb_rich = nb > threshold_otsu(nb[np.isfinite(stack.material["EDS Nb"])])
    se = stack.electron["SE"]
    maps = {
        "nb": fill_nan(stack.material["EDS Nb"]),
        "sn": fill_nan(stack.material["EDS Sn"]),
        "cu": fill_nan(stack.material["EDS Cu"]),
        "se": se,
        "se_g": np.hypot(*np.gradient(ndimage.gaussian_filter(se, 1))),
        "nb_rich": nb_rich.astype(float),
    }
    aggregates = {
        "eds_nb": ("nb", np.mean),
        "eds_sn": ("sn", np.mean),
        "eds_cu": ("cu", np.mean),
        "se_mean": ("se", np.mean),
        "se_texture": ("se", np.std),
        "se_edges": ("se_g", np.mean),
        "nb_rich_fraction": ("nb_rich", np.mean),
    }
    inside = np.isfinite(stack.height_um)
    height = remove_plane(np.where(inside, stack.height_um, np.nan), mask=inside)
    matrix = inside & ~nb_rich
    weight = ndimage.gaussian_filter(matrix.astype(float), 3.0 / px)
    background = ndimage.gaussian_filter(np.where(matrix, np.nan_to_num(height), 0.0), 3.0 / px) / np.maximum(
        weight, 1e-6
    )
    background[weight < 0.05] = np.nan

    def truth(rs, cs):
        h, m, b = height[rs, cs], nb_rich[rs, cs], background[rs, cs]
        use = m & np.isfinite(h) & np.isfinite(b)
        return float(np.mean(h[use] - b[use]) * 1e3) if use.sum() >= 10 else np.nan

    table = _tile_table(
        stack, tile_um, inside, maps, aggregates, truth, qualifies=lambda rs, cs: nb_rich[rs, cs].mean() > 0.5
    )
    cost, note = _afm_tile_cost(tile_um, *AFM_LINE["wire"])
    return Universe(
        "wire",
        "Find the Nb-rich filament bundles that stand most proud of the matrix and measure their relief",
        "bundle height above the surrounding Cu matrix (nm, AFM, plane removed)",
        table,
        list(aggregates),
        "eds_nb",
        tile_um,
        cost,
        note + " (line rate not stored for this scan: brass rate assumed)",
        [
            "No BSD on the wire: the cheap features are EDS fractions and SE only.",
            "Relief: Nb-rich pixels minus a local (3 um) Cu-matrix reference; signed, so not logged.",
        ],
    )


REQUESTS = {"brass": brass_request, "polymer": polymer_request, "wire": wire_request}


@dataclass
class SurveyProblem:
    """The brass request with two unknowns per tile: Cu-rich (EDS) and roughness (AFM)."""

    tiles: pd.DataFrame  # id, x_um, y_um, features, truth, q_true, q_survey, n_survey, fine_* features
    feature_cols: list
    cost_afm_s: float
    cost_eds_s: float = EDS_SPOT_S
    use_log: bool = True
    fine_cols: list | None = None  # native-resolution features, revealed by a zoom or an AFM visit
    cost_zoom_s: float = ZOOM_S


def brass_survey_problem(
    dose: float = 0.02, seed: int = 0, tile_um: float = 2.0, survey_bin: int = 1, zoom_s: float = ZOOM_S
) -> SurveyProblem:
    """Brass tiles inside the AFM field with a fast survey: EDS counts thinned to ``dose`` of the recording, and the
    electron image block-averaged by ``survey_bin`` (native features kept for zooms)."""
    universe = brass_request(tile_um)
    t = universe.tiles[universe.tiles.truth.notna()].reset_index(drop=True).copy()
    stack = _brass_stack()
    cube = load("brass", "EDS/eds_spectral_cube_counts.npy")
    counts = np.asarray(cube.data)
    energy_ev = np.asarray(load("brass", "EDS/eds_spectral_energy_eV.npy").data)
    transform = align.load_offsets("brass")["brass: EDS counts -> BSD height"]["transform"]
    rng = np.random.default_rng(seed)
    thinned = rng.binomial(np.round(counts).astype(np.int64), dose).astype(float) if dose < 1 else counts
    cu = align.place(
        np.clip(eds.line_map(thinned, energy_ev, 8.048)[0], 0, None), cube.extent, stack.extent, stack.shape, transform
    )
    zn = align.place(
        np.clip(eds.line_map(thinned, energy_ev, 8.639)[0], 0, None), cube.extent, stack.extent, stack.shape, transform
    )
    eds_pixel_um = abs(cube.extent[1] - cube.extent[0]) / counts.shape[1]
    area = (stack.pixel_um / eds_pixel_um) ** 2  # grid pixels per EDS pixel, to rescale counts
    tile_px = int(round(tile_um / stack.pixel_um))
    ratio, total = [], []
    for row in t.itertuples():
        rs = slice(int(row.i) * tile_px, int(row.i) * tile_px + tile_px)
        cs = slice(int(row.j) * tile_px, int(row.j) * tile_px + tile_px)
        c, z = np.nansum(cu[rs, cs]) * area, np.nansum(zn[rs, cs]) * area
        ratio.append(z / max(c + z, 1.0))
        total.append(c + z)
    t["r_survey"], t["n_survey"] = ratio, total
    # two phases with known ratios; tile spread from counting statistics plus the intrinsic spread within a phase
    alpha_ratio, beta_ratio, spread, prior_alpha = 0.284, 0.357, 0.012, 0.6
    sd = np.sqrt(np.clip(t.r_survey * (1 - t.r_survey), 1e-4, None) / np.maximum(t.n_survey, 1) + spread**2)
    like_alpha = norm.pdf(t.r_survey, alpha_ratio, sd) * prior_alpha
    like_beta = norm.pdf(t.r_survey, beta_ratio, sd) * (1 - prior_alpha)
    t["q_survey"] = like_alpha / (like_alpha + like_beta + 1e-300)
    t["q_true"] = t.qualifies.astype(float)
    fine_cols = [f"fine_{c}" for c in BRASS_FEATURES]
    for c in BRASS_FEATURES:
        t[f"fine_{c}"] = t[c]
    if survey_bin > 1:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            maps = brass_feature_maps(stack, survey_bin)
        for c in BRASS_FEATURES:
            m, how = maps[c]
            values = []
            for row in t.itertuples():
                a = m[
                    int(row.i) * tile_px : int(row.i) * tile_px + tile_px,
                    int(row.j) * tile_px : int(row.j) * tile_px + tile_px,
                ]
                values.append(float(how(a[np.isfinite(a)])) if np.isfinite(a).any() else np.nan)
            t[c] = values
    return SurveyProblem(t, list(universe.feature_cols), float(universe.cost_s), EDS_SPOT_S, True, fine_cols, zoom_s)


MATERIALS = {
    "brass": ("any", "Cu-rich", "Zn-rich"),
    "polymer": ("any", "LDPE", "PS"),
    "wire": ("any", "Nb-rich", "Cu-matrix"),
}
PROPERTIES = ("height_above_surroundings", "depth_below_surroundings", "relief_magnitude")
GOALS = ("top_k", "threshold", "list")
DEFAULT_CHANNEL = {"brass": "SE", "polymer": "BSD sum", "wire": "SE"}


@dataclass
class FeatureQuery:
    """A typed request over detected features, as an agent fills it from plain language."""

    sample: str
    material: str = "any"
    min_area_um2: float | None = None
    max_area_um2: float | None = None
    property: str = "height_above_surroundings"
    goal: str = "top_k"
    k: int | None = 5
    threshold_nm: float | None = None
    polarity: str = "any"  # any, bright or dark in the image channel
    channel: str | None = None  # electron image whose features are searched (default per sample)

    def validate(self) -> FeatureQuery:
        if self.sample not in MATERIALS:
            raise ValueError(f"unknown sample {self.sample}")
        if self.material not in MATERIALS[self.sample]:
            raise ValueError(
                f"material '{self.material}' cannot be told apart on {self.sample}; options: {MATERIALS[self.sample]}"
            )
        if self.property not in PROPERTIES or self.goal not in GOALS:
            raise ValueError(f"property must be one of {PROPERTIES}; goal one of {GOALS}")
        if self.goal == "threshold" and self.threshold_nm is None:
            raise ValueError("goal 'threshold' needs threshold_nm")
        if self.goal == "top_k" and not self.k:
            raise ValueError("goal 'top_k' needs k")
        return self

    def describe(self) -> str:
        material = f"{self.material} " if self.material != "any" else ""
        polarity = f"{self.polarity} " if self.polarity != "any" else ""
        size = (
            f" of {self.min_area_um2 or 0:g}-{self.max_area_um2 or 'inf'} um^2"
            if self.min_area_um2 or self.max_area_um2
            else ""
        )
        prop = self.property.replace("_", " ")
        goal = {
            "top_k": f"; the {self.k} with the largest {prop}",
            "threshold": f"; those with {prop} > {self.threshold_nm:g} nm" if self.threshold_nm is not None else "",
            "list": "; list them",
        }[self.goal]
        return f"{self.sample}: {material}{polarity}features{size}{goal}"


@lru_cache(maxsize=3)
def material_maps(sample: str) -> dict:
    """``{material: fraction map in [0, 1]}`` on the stack grid, from cheap channels only."""
    stack = stacks.build(sample)
    if sample == "brass":
        p = eds.two_phase_posterior(stack.material["EDS Zn/(Cu+Zn)"])[0]
        return {"Cu-rich": p, "Zn-rich": 1 - p}
    if sample == "wire":
        from skimage.filters import threshold_otsu

        nb = ndimage.gaussian_filter(fill_nan(stack.material["EDS Nb"]), 0.3 / stack.pixel_um)
        rich = (nb > threshold_otsu(nb)).astype(float)
        return {"Nb-rich": rich, "Cu-matrix": 1 - rich}
    log_sum = ndimage.gaussian_filter(np.log(stack.electron["BSD sum"]), 1.0)
    median = np.median(log_sum)
    ldpe = (log_sum < median - 2.5 * 1.4826 * np.median(np.abs(log_sum - median))).astype(float)  # lower mean Z
    return {"LDPE": ldpe, "PS": 1 - ldpe}


@lru_cache(maxsize=3)
def bsd_height_um(sample: str):
    """BSD-only height (um): the quadrant-slope reconstruction with nominal k, no AFM; None without BSD."""
    from .bsd import quadrant_slope_height

    stack = stacks.build(sample)
    return quadrant_slope_height(stack.quadrants, stack.pixel_um) if stack.quadrants else None


def compile_query(query: FeatureQuery, features: pd.DataFrame | None = None):
    """Compile a feature request into a :class:`Universe` and the table of matching features.

    ``features`` is the table of features detected in the electron image (:func:`contrast.feature_table` by default):
    id, target, row, col, x_um, y_um, area_um2, peak_z, polarity, label, channel contrasts "... (sd)" and
    "height (nm)" (the hidden AFM value, used only to score replays).
    """
    query.validate()
    stack = stacks.build(query.sample)
    channel = query.channel or DEFAULT_CHANNEL[query.sample]
    f = contrast.feature_table(stack, channel) if features is None else features
    f = f[f.target == channel].reset_index(drop=True)
    if f.empty:
        raise ValueError(f"no detected features for {query.sample} / {channel}")
    materials, height = material_maps(query.sample), bsd_height_um(query.sample)
    rr, cc = np.ogrid[: stack.shape[0], : stack.shape[1]]
    line_um, line_hz = AFM_LINE[query.sample]
    rows = []
    for r in f.itertuples():
        radius = max(1.0, np.sqrt(r.area_um2 / np.pi) / stack.pixel_um)
        d2 = (rr - r.row) ** 2 + (cc - r.col) ** 2
        disc, ring = d2 <= radius**2, (d2 > radius**2) & (d2 <= (radius + max(2.0, 0.6 / stack.pixel_um)) ** 2)
        row = {
            "id": int(r.id),
            "i": int(r.row // 20),
            "j": int(r.col),
            "x_um": r.x_um,
            "y_um": r.y_um,
            "area_um2": r.area_um2,
            "peak_z": r.peak_z,
            "polarity": r.polarity,
            "sign": 1.0 if r.polarity == "bright" else -1.0,
            "label": r.label,
        }
        for name, m in materials.items():
            row[f"frac_{name}"] = float(np.nanmean(m[disc])) if np.isfinite(m[disc]).any() else np.nan
        if height is not None:
            row["bsd_height_contrast_nm"] = float((np.nanmean(height[disc]) - np.nanmean(height[ring])) * 1e3)
        for c in f.columns:  # cheap channel contrasts only; FIRE is an expensive measurement
            if c.endswith("(sd)") and not c.startswith("FIRE"):
                row["c_" + c.replace(" (sd)", "").replace(" ", "_").replace("/", "_")] = f.loc[r.Index, c]
        h = f.loc[r.Index, "height (nm)"]
        h = {"height_above_surroundings": h, "depth_below_surroundings": -h, "relief_magnitude": abs(h)}[query.property]
        row["truth"] = float(h) if pd.notna(h) else np.nan
        row["window_um"] = max(2.0, 2 * np.sqrt(r.area_um2) + 1.0)
        row["cost_s"] = int(np.ceil(row["window_um"] / line_um)) / line_hz + OVERHEAD_S
        rows.append(row)
    df = pd.DataFrame(rows)
    keep = pd.Series(True, index=df.index)
    if query.material != "any":
        keep &= df[f"frac_{query.material}"] >= 0.5
    if query.min_area_um2 is not None:
        keep &= df.area_um2 >= query.min_area_um2
    if query.max_area_um2 is not None:
        keep &= df.area_um2 <= query.max_area_um2
    if query.polarity != "any":
        keep &= df.polarity == query.polarity
    df["qualifies"] = keep
    features_used = [
        c
        for c in df.columns
        if c.startswith(("c_", "frac_")) or c in ("area_um2", "peak_z", "sign", "bsd_height_contrast_nm")
    ]
    features_used = [c for c in features_used if df[c].notna().mean() > 0.9]
    df[features_used] = df[features_used].fillna(df[features_used].median())
    proxy = "bsd_height_contrast_nm" if "bsd_height_contrast_nm" in features_used else "peak_z"
    if query.property == "depth_below_surroundings" and proxy == "bsd_height_contrast_nm":
        df["neg_bsd_height_contrast_nm"] = -df.bsd_height_contrast_nm
        features_used.append("neg_bsd_height_contrast_nm")
        proxy = "neg_bsd_height_contrast_nm"
    source = "EDS" if query.sample != "polymer" else "BSD darkness (EDS cannot tell PS from LDPE)"
    universe = Universe(
        query.sample,
        query.describe(),
        f"AFM {query.property.replace('_', ' ')} (nm, feature minus ring)",
        df,
        features_used,
        proxy,
        float(df.window_um.median()),
        float(df.cost_s.median()),
        f"per feature: window = max(2 um, 2 sqrt(area) + 1 um); lines at {line_hz} Hz + {OVERHEAD_S:.0f} s",
        [f"features detected in the {channel} image", f"material from {source}"],
        log_values=False,
        goal="threshold" if query.goal == "threshold" else "top_k",
        threshold=query.threshold_nm,
    )
    return universe, df[df.qualifies].reset_index(drop=True)


def query_from_dict(fields: dict) -> FeatureQuery:
    """Build a query from a tool call's arguments, ignoring unknown keys."""
    return FeatureQuery(**{k: v for k, v in fields.items() if k in FeatureQuery.__dataclass_fields__})
