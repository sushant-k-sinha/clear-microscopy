"""Physics behind what each channel can see, and the measurements it enables.

Backscatter yield sets which phases the BSD sum can separate: Reuter's fit of the backscatter coefficient against
atomic number, combined by mass fraction (Castaing's rule). A thin film on a brighter substrate turns the BSD sum
into a thickness gauge, and dilutes the slope signal, which is why the slope constant k is specimen dependent. The
non-contact BSD thickness map, compared domain by domain with AFM, shows how far the AFM tip compresses soft domains;
Hertz and Sneddon contact mechanics give the expected size of that compression at the FIRE imaging load.

References: Goldstein et al., *Scanning Electron Microscopy and X-ray Microanalysis* (Springer, 2018); Reimer,
*Scanning Electron Microscopy* (Springer, 1998); Joy, *Monte Carlo Modeling for Electron Microscopy and
Microanalysis* (OUP, 1995); Johnson, *Contact Mechanics* (CUP, 1985).
"""

from __future__ import annotations

import json

import numpy as np
from scipy import ndimage

from . import align, bsd
from .data import RESULTS, downsample, load, read_meta

ELEMENTS = {  # atomic number and atomic mass (g/mol)
    "H": (1, 1.008),
    "C": (6, 12.011),
    "O": (8, 15.999),
    "Si": (14, 28.086),
    "Cu": (29, 63.546),
    "Zn": (30, 65.38),
    "Nb": (41, 92.906),
    "Sn": (50, 118.71),
    "Ta": (73, 180.95),
}
MATERIALS = {  # mass fractions and density (g/cm^3)
    "alpha brass (Cu-30Zn)": ({"Cu": 0.70, "Zn": 0.30}, 8.53),
    "beta brass (Cu-45Zn)": ({"Cu": 0.55, "Zn": 0.45}, 8.40),
    "polystyrene (C8H8)": ({"C": 0.9226, "H": 0.0774}, 1.05),
    "polyethylene (CH2)n": ({"C": 0.8563, "H": 0.1437}, 0.92),
    "Nb3Sn": ({"Nb": 0.7013, "Sn": 0.2987}, 8.92),
    "Cu": ({"Cu": 1.0}, 8.96),
    "Si": ({"Si": 1.0}, 2.33),
}
TIP_MODULUS_GPA, TIP_POISSON = 169.0, 0.27  # silicon tip


def reuter_eta(z):
    """Backscatter coefficient at normal incidence against atomic number (Reuter 1972; weakly energy dependent)."""
    z = np.asarray(z, float)
    return -0.0254 + 0.016 * z - 1.86e-4 * z**2 + 8.3e-7 * z**3


def compound_eta(mass_fractions: dict) -> float:
    """Backscatter coefficient of a compound: mass-fraction-weighted element coefficients (Castaing's rule)."""
    return float(sum(w * reuter_eta(ELEMENTS[el][0]) for el, w in mass_fractions.items()))


def mean_z(mass_fractions: dict) -> float:
    return float(sum(w * ELEMENTS[el][0] for el, w in mass_fractions.items()))


def kanaya_okayama_um(mass_fractions: dict, density: float, beam_kv: float = 15.0) -> float:
    """Electron range (um): ``R = 0.0276 A E^1.67 / (Z^0.889 rho)`` with E in keV."""
    a = sum(w * ELEMENTS[el][1] for el, w in mass_fractions.items())
    return float(0.0276 * a * beam_kv**1.67 / (mean_z(mass_fractions) ** 0.889 * density))


def yield_contrast(material_a: str, material_b: str) -> float:
    """Backscatter contrast between two materials, ``(eta_max - eta_min) / eta_max`` (Goldstein et al.)."""
    eta = [compound_eta(MATERIALS[m][0]) for m in (material_a, material_b)]
    return (max(eta) - min(eta)) / max(eta)


def material_table(beam_kv: float = 15.0) -> list:
    """Mean atomic number, backscatter coefficient and electron range of the materials in the three samples."""
    return [
        {
            "material": name,
            "mean_z": mean_z(fractions),
            "eta": compound_eta(fractions),
            "range_um": kanaya_okayama_um(fractions, density, beam_kv),
        }
        for name, (fractions, density) in MATERIALS.items()
    ]


def monte_carlo_thin_film() -> dict:
    """Simulated slope constant of a PS film on Si against film thickness, relative to bulk brass (see the file)."""
    return json.loads((RESULTS / "monte_carlo_thin_film.json").read_text())


def _reduced_modulus_pa(modulus_gpa: float, poisson: float) -> float:
    return 1.0 / ((1 - poisson**2) / (modulus_gpa * 1e9) + (1 - TIP_POISSON**2) / (TIP_MODULUS_GPA * 1e9))


def hertz_indentation_nm(modulus_gpa: float, force_nn: float, radius_nm: float, poisson: float = 0.35) -> float:
    """Sphere on an elastic half-space: ``delta = (9 F^2 / (16 R E*^2))^(1/3)``."""
    e_star = _reduced_modulus_pa(modulus_gpa, poisson)
    return float((9 * (force_nn * 1e-9) ** 2 / (16 * radius_nm * 1e-9 * e_star**2)) ** (1 / 3) * 1e9)


def sneddon_indentation_nm(modulus_gpa: float, force_nn: float, half_angle_deg: float, poisson: float = 0.35) -> float:
    """Rigid cone on an elastic half-space: ``F = (2 / pi) E* tan(alpha) delta^2``."""
    e_star = modulus_gpa * 1e9 / (1 - poisson**2)
    return float(np.sqrt(np.pi * force_nn * 1e-9 / (2 * e_star * np.tan(np.radians(half_angle_deg)))) * 1e9)


def _eiv_slope(a, b) -> float:
    """Errors-in-variables slope of ``a`` on ``b``: geometric mean of the forward and inverse reverse OLS slopes."""
    forward, reverse = (a @ b) / (b @ b), (a @ a) / (a @ b)
    return float(np.sign(forward) * np.sqrt(abs(forward * reverse)))


def _nan_gauss(a, sigma_px: float, mask):
    if sigma_px <= 0:
        return np.where(mask, a, np.nan)
    weight = ndimage.gaussian_filter(mask.astype(float), sigma_px)
    with np.errstate(invalid="ignore", divide="ignore"):
        return ndimage.gaussian_filter(np.where(mask, a, 0.0), sigma_px) / weight


def _highpass(a, mask, pixel_um: float, cutoff_um: float = 6.0):
    return a - _nan_gauss(a, cutoff_um / pixel_um, mask)


def _plane_residual(a, mask):
    yy, xx = np.nonzero(mask)
    design = np.column_stack([np.ones(len(yy)), xx, yy])
    return a[mask] - design @ np.linalg.lstsq(design, a[mask], rcond=None)[0]


def k_by_band(stack: bsd.HeightStack, edges_um=(0.1, 0.2, 0.4, 0.8, 1.6, 3.2)) -> list:
    """Slope constant k band by band: errors-in-variables regression of AFM slope on the BSD slope signal.

    A k that grew toward short wavelengths would mean the slope signal is blurred there; a constant k means the
    asymmetry is diluted uniformly (for a film on a substrate, by electrons from the flat substrate).
    """
    measured = np.isfinite(stack.reference)
    sx, sy = bsd.slope_signals(stack.quadrants)
    gy_rows, gx = np.gradient(np.where(measured, stack.reference, np.nanmean(stack.reference)), stack.pixel_um)
    slopes, signals = {"x": gx, "y": -gy_rows}, {"x": -sx, "y": -sy}  # convention: dz/dx = -k Sx, dz/dy_up = -k Sy
    rows = []
    for lo, hi in zip(edges_um[:-1], edges_um[1:], strict=True):
        inside = ndimage.binary_erosion(measured, iterations=max(1, int(round(2 * hi / stack.pixel_um))))
        if inside.sum() < 200:
            continue
        for axis in ("x", "y"):
            a = _nan_gauss(slopes[axis], lo / stack.pixel_um, measured) - _nan_gauss(
                slopes[axis], hi / stack.pixel_um, measured
            )
            finite = np.isfinite(signals[axis])
            s = signals[axis]
            b = _nan_gauss(s, lo / stack.pixel_um, finite) - _nan_gauss(s, hi / stack.pixel_um, finite)
            use = inside & np.isfinite(a) & np.isfinite(b)
            a, b = a[use] - a[use].mean(), b[use] - b[use].mean()
            rows.append(
                {
                    "sample": stack.sample,
                    "axis": axis,
                    "band_um": f"{lo:g}-{hi:g}",
                    "r": float(np.corrcoef(a, b)[0, 1]),
                    "k_forward": float((a @ b) / (b @ b)),
                    "k_reverse": float((a @ a) / (a @ b)),
                    "k": _eiv_slope(a, b),
                    "n": int(use.sum()),
                }
            )
    return rows


def thickness_map(stack: bsd.HeightStack, beta_per_nm: float | None = None, cutoff_um: float = 6.0) -> dict:
    """Film thickness variation (nm) from BSD brightness, ``ln S = c - beta t``, with a held-out check against AFM.

    ``beta_per_nm`` from the Monte Carlo needs no AFM; None fits one scale per fold on the training quadrants.
    Wavelengths longer than ``cutoff_um`` are removed from both maps: slow brightness drifts are not thickness.
    """
    px = stack.pixel_um
    log_s = ndimage.gaussian_filter(np.log(bsd.total_signal(stack.quadrants)), 1.0)
    ref_nm = stack.reference * 1000.0
    measured = np.isfinite(ref_nm)
    log_s_hp = _highpass(log_s, np.ones_like(measured), px, cutoff_um)
    ref_hp = _highpass(ref_nm, measured, px, cutoff_um)
    folds = []
    for name, train, test in bsd.quadrant_folds(measured, margin_px=6):
        tr, te = train & np.isfinite(ref_hp), test & np.isfinite(ref_hp)
        scale = (
            1.0 / beta_per_nm
            if beta_per_nm
            else _eiv_slope(ref_hp[tr] - ref_hp[tr].mean(), -(log_s_hp[tr] - log_s_hp[tr].mean()))
        )
        pred = -scale * (log_s_hp - np.nanmean(log_s_hp[tr]))
        diff = pred[te] - ref_hp[te]
        folds.append(
            {
                "fold": name,
                "r": float(np.corrcoef(pred[te], ref_hp[te])[0, 1]),
                "rmse_nm": float(np.sqrt(np.mean((diff - diff.mean()) ** 2))),
                "amplitude_ratio": float(np.polyfit(ref_hp[te], pred[te], 1)[0]),
            }
        )
    m = measured & np.isfinite(ref_hp)
    scale = (
        1.0 / beta_per_nm
        if beta_per_nm
        else _eiv_slope(ref_hp[m] - ref_hp[m].mean(), -(log_s_hp[m] - log_s_hp[m].mean()))
    )
    return {
        "thickness_nm": -scale * (log_s_hp - np.nanmedian(log_s_hp)),
        "afm_nm": ref_hp,
        "afm_mask": measured,
        "folds": folds,
        "beta_per_nm": 1.0 / scale,
    }


def k_calibration(stack: bsd.HeightStack, n_tiles=(1, 2, 4, 8), tile_um=5.0, repeats=30, seed=0, cutoff_um=6.0) -> list:
    """k fitted from a few AFM tiles placed at random or where the uncalibrated BSD height shows most relief.

    Reports k, its error against the k fitted on all AFM, and the held-out relief error of the calibrated Quadrant
    Slope height, with the nominal k and the all-AFM k on the same pixels.
    """
    px = stack.pixel_um
    ref_nm = stack.reference * 1000.0
    measured = np.isfinite(ref_nm)
    unit = bsd.quadrant_slope_height(stack.quadrants, px, k=1.0) * 1000.0
    ref_hp = _highpass(ref_nm, measured, px, cutoff_um)
    unit_hp = _highpass(unit, np.ones_like(measured), px, cutoff_um)
    k_all = _eiv_slope(ref_hp[measured] - ref_hp[measured].mean(), unit_hp[measured] - unit_hp[measured].mean())

    def rmse(k, mask):
        d = k * unit_hp[mask] - ref_hp[mask]
        return float(np.sqrt(np.mean((d - d.mean()) ** 2)))

    def fit_k(tiles):
        labels, n = ndimage.label(tiles)
        a = np.concatenate([_plane_residual(ref_nm, labels == t) for t in range(1, n + 1)])
        b = np.concatenate([_plane_residual(unit, labels == t) for t in range(1, n + 1)])
        return _eiv_slope(a, b)

    size = int(round(tile_um / px))
    half = size // 2
    valid = ndimage.binary_erosion(measured, iterations=half + 1)
    mean = ndimage.uniform_filter(unit, size)
    relief = np.sqrt(np.clip(ndimage.uniform_filter(unit * unit, size) - mean * mean, 0, None))
    cy, cx = np.nonzero(valid)
    rng = np.random.default_rng(seed)
    rows = []

    def record(n, placement, rep, tiles):
        tiles = tiles & measured
        k = fit_k(tiles)
        held_out = measured & ~tiles
        rows.append(
            {
                "sample": stack.sample,
                "n_tiles": n,
                "placement": placement,
                "rep": rep,
                "k": k,
                "k_all_afm": k_all,
                "k_error": abs(k / k_all - 1),
                "rmse_calibrated_nm": rmse(k, held_out),
                "rmse_nominal_nm": rmse(bsd.K_NOMINAL, held_out),
                "rmse_all_afm_k_nm": rmse(k_all, held_out),
            }
        )

    for n in n_tiles:
        tiles = np.zeros_like(measured)
        score = np.where(valid, relief, -np.inf)
        for _ in range(n):
            j = np.unravel_index(np.argmax(score), score.shape)
            if not np.isfinite(score[j]):
                break
            tiles[j[0] - half : j[0] + half, j[1] - half : j[1] + half] = True
            score[max(0, j[0] - size) : j[0] + size, max(0, j[1] - size) : j[1] + size] = -np.inf
        record(n, "relief", 0, tiles)
        for rep in range(repeats):
            tiles = np.zeros_like(measured)
            for _ in range(n):
                j = rng.integers(len(cy))
                tiles[cy[j] - half : cy[j] + half, cx[j] - half : cx[j] + half] = True
            record(n, "random", rep, tiles)
    return rows


def _fire_on_grid(path: str, factor: int = 2):
    folder = "fine_area/SEM_BSD_AFM/"
    grid = load("polymer", folder + "bsd_composition.tif")
    transform = align.load_offsets("polymer")["polymer: FIRE stiffness -> BSD composition"]["transform"]
    channel = load("polymer", folder + path)
    return downsample(align.place(channel.data, channel.extent, grid.extent, grid.shape, transform), factor)


def fire_load(soft_quantile: float = 0.25, smooth_px: float = 2.0) -> dict:
    """FIRE imaging load from the file metadata (setpoint deflection times spring constant), the measured adhesion on
    each phase, and the expected compression of the soft phase relative to the stiff one (Hertz sphere, Sneddon cone).

    Moduli: PS 2-3 GPa; the soft phase 0.05-0.2 GPa at kHz rates on this sample type.
    """
    raw = read_meta("polymer", "fine_area/SEM_BSD_AFM/fire_topography_trace_processed.tif")["source_frame_info"]
    raw = raw["meta_data_raw_0"]
    spring = float(str(raw["afm_tip_spring_constant"]).split()[0])
    radius = float(str(raw["afm_tip_radius"]).split()[0])
    half_angle = float(raw["afm_tip_half_angle"])
    setpoint_nm = float(raw["afm_setpoint"])
    force = spring * setpoint_nm  # N/m times nm = nN
    stiffness, adhesion = _fire_on_grid("fire_stiffness_trace.tif"), _fire_on_grid("fire_adhesion_trace.tif")
    valid = np.isfinite(stiffness) & np.isfinite(adhesion)
    log_k = np.log(np.clip(np.where(valid, stiffness, np.nanmedian(stiffness)), 1e-9, None))
    log_k = ndimage.gaussian_filter(log_k, smooth_px)
    soft = valid & (log_k < np.quantile(log_k[valid], soft_quantile))
    hard = valid & (log_k > np.quantile(log_k[valid], 1 - soft_quantile))
    adhesion_soft, adhesion_hard = float(np.nanmedian(adhesion[soft])), float(np.nanmedian(adhesion[hard]))
    rows = []
    for e_soft in (0.05, 0.1, 0.2):
        for e_hard in (2.0, 3.0):
            for f_soft, f_hard, load_kind in (
                (force, force, "setpoint"),
                (force + adhesion_soft, force + adhesion_hard, "setpoint + adhesion"),
            ):
                hertz = hertz_indentation_nm(e_soft, f_soft, radius, 0.45) - hertz_indentation_nm(
                    e_hard, f_hard, radius, 0.35
                )
                cone = sneddon_indentation_nm(e_soft, f_soft, half_angle, 0.45) - sneddon_indentation_nm(
                    e_hard, f_hard, half_angle, 0.35
                )
                rows.append(
                    {
                        "soft_modulus_gpa": e_soft,
                        "stiff_modulus_gpa": e_hard,
                        "load": load_kind,
                        "hertz_difference_nm": hertz,
                        "sneddon_difference_nm": cone,
                    }
                )
    return {
        "spring_constant_n_per_m": spring,
        "tip_radius_nm": radius,
        "tip_half_angle_deg": half_angle,
        "setpoint_deflection_nm": setpoint_nm,
        "setpoint_force_nn": force,
        "adhesion_soft_nn": adhesion_soft,
        "adhesion_stiff_nn": adhesion_hard,
        "compression": rows,
    }


def domain_protrusions(stack: bsd.HeightStack, soft_quantile=0.25, smooth_px=2.0, min_px=20, ring=(2, 5), seed=0):
    """Soft domains (labelled from AFM stiffness, independent of BSD): protrusion above a ring of stiff matrix, from
    AFM height and from the BSD thickness map. A positive BSD-minus-AFM difference means the AFM under-reads the
    domain, as tip compression would. Returns per-domain rows and a summary with a bootstrap 95% interval."""
    thickness = thickness_map(stack)
    stiffness, adhesion = _fire_on_grid("fire_stiffness_trace.tif"), _fire_on_grid("fire_adhesion_trace.tif")
    valid = thickness["afm_mask"] & np.isfinite(stiffness) & np.isfinite(thickness["afm_nm"]) & np.isfinite(adhesion)
    log_k = np.log(np.clip(np.where(np.isfinite(stiffness), stiffness, np.nanmedian(stiffness)), 1e-9, None))
    log_k = ndimage.gaussian_filter(log_k, smooth_px)
    soft = ndimage.binary_opening(valid & (log_k < np.quantile(log_k[valid], soft_quantile)), iterations=1)
    stiff = valid & (log_k > np.quantile(log_k[valid], 0.5))
    labels, n = ndimage.label(soft)
    rows = []
    for i in range(1, n + 1):
        domain = labels == i
        core = ndimage.binary_erosion(domain, iterations=1)
        surround = ndimage.binary_dilation(domain, iterations=ring[1]) & ~ndimage.binary_dilation(
            domain, iterations=ring[0]
        )
        surround &= stiff
        if domain.sum() < min_px or core.sum() < 5 or surround.sum() < 10:
            continue
        afm = float(np.nanmean(thickness["afm_nm"][core]) - np.nanmean(thickness["afm_nm"][surround]))
        bsd_nm = float(np.nanmean(thickness["thickness_nm"][core]) - np.nanmean(thickness["thickness_nm"][surround]))
        rows.append(
            {
                "area_um2": float(domain.sum() * stack.pixel_um**2),
                "diameter_um": float(2 * np.sqrt(domain.sum() / np.pi) * stack.pixel_um),
                "afm_protrusion_nm": afm,
                "bsd_protrusion_nm": bsd_nm,
                "bsd_minus_afm_nm": bsd_nm - afm,
                "adhesion_nn": float(np.nanmedian(adhesion[core])),
            }
        )
    diff = np.array([r["bsd_minus_afm_nm"] for r in rows])
    rng = np.random.default_rng(seed)
    boots = [np.mean(rng.choice(diff, len(diff))) for _ in range(2000)]
    big = np.array([r["diameter_um"] >= 1.5 for r in rows])
    summary = {
        "n_domains": len(rows),
        "mean_difference_nm": float(diff.mean()),
        "median_difference_nm": float(np.median(diff)),
        "ci95_nm": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "fraction_positive": float((diff > 0).mean()),
        "n_resolved": int(big.sum()),
        "mean_difference_resolved_nm": float(diff[big].mean()),
        "beta_per_nm": thickness["beta_per_nm"],
        "corr_difference_vs_adhesion": float(np.corrcoef(diff, [r["adhesion_nn"] for r in rows])[0, 1]),
    }
    return rows, summary
