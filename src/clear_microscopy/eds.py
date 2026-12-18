"""Energy-dispersive X-ray spectroscopy (EDS): line maps, composition ratios, detector artifacts, and an audit of
which element maps a spectrum actually supports."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear, minimize
from scipy.special import erfc

from .data import PROJECT, sample_dir

MN_KA_FWHM_EV = 130.0  # silicon drift detector resolution at Mn K-alpha (5.899 keV)


def detector_fwhm_ev(energy_kev: float, fwhm_mn_ev: float = MN_KA_FWHM_EV) -> float:
    """Detector resolution at an energy, scaled from Mn K-alpha with the Fano-limited square-root law."""
    return float(np.sqrt(fwhm_mn_ev**2 + 2.5 * (energy_kev - 5.899) * 1000))


def window(energy_ev, center_kev: float, width_ev: float | None = None):
    """Boolean mask of the channels within a window (default 1.2 FWHM) around a line."""
    width_ev = width_ev or 1.2 * detector_fwhm_ev(center_kev)
    center_ev = center_kev * 1000
    return (energy_ev >= center_ev - width_ev / 2) & (energy_ev <= center_ev + width_ev / 2)


def line_map(cube, energy_ev, center_kev: float, width_ev: float | None = None):
    """Net and gross counts of a line per pixel: window counts minus a background from two equal side windows."""
    peak_window = window(energy_ev, center_kev, width_ev)
    gross = np.asarray(cube[..., peak_window], dtype=np.float64).sum(-1)
    width = int(peak_window.sum())
    index = np.flatnonzero(peak_window)
    below = slice(max(index[0] - width, 0), index[0])
    above = slice(index[-1] + 1, index[-1] + 1 + width)
    background = 0.5 * (
        np.asarray(cube[..., below], dtype=np.float64).sum(-1) + np.asarray(cube[..., above], dtype=np.float64).sum(-1)
    )
    return gross - background, gross


def ratio_with_ci(net_a, gross_a, net_b, gross_b, z: float = 1.96):
    """Fraction ``A / (A + B)`` with a delta-method Poisson interval (gross counts set the variance).

    Returns the ratio, its lower and upper bounds, and its standard error.
    """
    a = np.clip(net_a, 1e-9, None)
    b = np.clip(net_b, 1e-9, None)
    total = a + b
    ratio = a / total
    se = np.sqrt((b / total**2) ** 2 * gross_a + (a / total**2) ** 2 * gross_b)
    return ratio, ratio - z * se, ratio + z * se, se


def two_phase_posterior(values, iterations: int = 500, tol: float = 1e-10):
    """Posterior probability of the lower-mean phase under a two-component Gaussian mixture (EM, NaN ignored).

    Returns the posterior map (NaN where the input is NaN) and the fitted ``(means, sds, weights)``, lower phase first.
    """
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    x = values[finite]
    means = np.percentile(x, [25, 75]).astype(float)
    sds = np.full(2, x.std() / 2 + 1e-12)
    weights = np.array([0.5, 0.5])
    previous = -np.inf
    for _ in range(iterations):
        density = weights * np.exp(-0.5 * ((x[:, None] - means) / sds) ** 2) / (sds * np.sqrt(2 * np.pi))
        total = density.sum(1, keepdims=True) + 1e-300
        log_likelihood = float(np.log(total).sum())
        resp = density / total
        n = resp.sum(0)
        weights = n / len(x)
        means = (resp * x[:, None]).sum(0) / n
        sds = np.sqrt((resp * (x[:, None] - means) ** 2).sum(0) / n) + 1e-12
        if log_likelihood - previous < tol * abs(log_likelihood):
            break
        previous = log_likelihood
    order = np.argsort(means)
    means, sds, weights = means[order], sds[order], weights[order]
    density = weights * np.exp(-0.5 * ((x[:, None] - means) / sds) ** 2) / sds
    posterior = np.full(values.shape, np.nan)
    posterior[finite] = density[:, 0] / (density.sum(1) + 1e-300)
    return posterior, (means, sds, weights)


# The element-map audit. Each claimed element is tested against a model of the sample's major (matrix) elements: an
# SDD line-shape fit with and without the element, after the matrix's detector artifacts are accounted for (Si-escape
# peaks subtracted at their predicted size, pile-up sum peaks fitted with a bounded amplitude). A confirming line of the
# element must also be present when its expected significance is high.

SI_KA_KEV = 1.7397  # Si K-alpha: escape peaks sit this far below their parent line
SI_K_EDGE_KEV = 1.839  # photons below the Si K edge cannot produce escape peaks
PILEUP_RESOLVING_S = 100e-9  # pulse-pair resolving time of the fast channel
PILEUP_MAX_FACTOR = 5.0  # sum peaks fitted in [0, 5x] the 100 ns prediction (resolving time up to 500 ns)
SHAPE_SYSTEMATIC = 0.01  # line-shape systematic: 1% of the overlapping matrix counts, added in quadrature
TYPICAL_SHAPE = np.array(
    [0.0, 0.055, 0.0025, 0.03, 0.06]
)  # offset, noise and Fano terms (keV), tail fraction, tail (keV)
OFFSET_GRID_KEV = np.arange(-0.030, 0.0301, 0.005)  # local calibration offsets tried in every window
_EDGE_OVER_LINE = {"K": 1.05, "L": 1.10, "M": 1.15}  # approximate absorption edge / line energy
SUPPLEMENT = Path(os.environ.get("CLEAR_SUPPLEMENT", PROJECT / "data" / "challenge_supplement"))


@lru_cache(maxsize=1)
def xray_lines() -> dict:
    """``{element: {line: (energy keV, weight)}}`` from the exspy/HyperSpy X-ray database (vendored, order kept)."""
    table = json.loads(Path(__file__).with_name("xray_lines.json").read_text())
    return {el: {name: (float(e), float(w)) for name, (e, w) in lines.items()} for el, lines in table.items()}


def _fwhm_kev(energy_kev):
    # The audit's resolution model: 130 eV at the Mn K-alpha centroid used in its calibration (5.895 keV).
    return np.sqrt(MN_KA_FWHM_EV**2 + 2.5 * (np.asarray(energy_kev) * 1000 - 5895.0)) / 1000.0


def line_family(element: str, beam_kv: float = 15.0, e_min_kev: float = 0.15, e_max_kev: float = 14.0):
    """The strongest family (K, then L, then M) the beam excites, with its lines sorted by weight.

    A family counts as excited when the beam energy exceeds 1.15 times its approximate absorption edge.
    Returns ``(letter, [(energy keV, weight), ...])``, or ``(None, [])``.
    """
    lines = xray_lines().get(element, {})
    for letter in ("K", "L", "M"):
        found = [
            (e, w)
            for name, (e, w) in lines.items()
            if name.startswith(letter) and e_min_kev <= e <= e_max_kev and e * _EDGE_OVER_LINE[letter] < beam_kv / 1.15
        ]
        if found:
            return letter, sorted(found, key=lambda line: -line[1])
    return None, []


def si_escape_fraction(energy_kev, omega_k: float = 0.047, jump: float = 10.8, mu_k: float = 350.0):
    """Si-escape counts per parent count for a thick Si detector at normal incidence (Reed and Ware, 1972).

    ``P = omega_K / 2 (1 - 1/r) [1 - (mu_K / mu_I) ln(1 + mu_I / mu_K)]``, with the Si mass attenuation ``mu_I``
    from a power law through NIST values (2777 cm^2/g at 2 keV, 435 at 4 keV); returned as ``P / (1 - P)``.
    """
    energy = np.asarray(energy_kev, dtype=np.float64)
    mu_i = 2777.0 * (2.0 / energy) ** 2.674
    x = mu_k / mu_i
    p = 0.5 * omega_k * (1 - 1 / jump) * (1 - x * np.log(1 + 1 / x))
    return np.where(energy > SI_K_EDGE_KEV, p / (1 - p), 0.0)


def line_response(energy_kev, center_kev, sigma_kev, tail_fraction, tail_kev):
    """Unit-area SDD response: a Gaussian plus a low-energy exponential tail (incomplete charge collection)."""
    gauss = np.exp(-0.5 * ((energy_kev - center_kev) / sigma_kev) ** 2) / (sigma_kev * np.sqrt(2 * np.pi))
    if tail_fraction <= 0:
        return gauss
    b = max(tail_kev, 1e-4)
    z = (energy_kev - center_kev) / b + sigma_kev**2 / (2 * b**2)
    tail = (
        np.exp(np.clip(z, -700, 50))
        * erfc(((energy_kev - center_kev) / sigma_kev + sigma_kev / b) / np.sqrt(2))
        / (2 * b)
    )
    return (1 - tail_fraction) * gauss + tail_fraction * tail


def fit_window(energy_ev, counts, families: dict, window_kev, n_background: int = 3, shape=None, upper=None) -> dict:
    """Fit a spectrum window with line families plus a polynomial background (Poisson weights).

    Parameters
    ----------
    energy_ev, counts : array
        Channel energies (eV) and counts.
    families : dict
        ``{name: [(energy keV, weight), ...]}``; each family has one non-negative amplitude, the counts in its
        weight-1 line.
    window_kev : tuple
        Fitting window (keV).
    shape : array, optional
        Detector line shape ``(offset, noise, Fano, tail fraction, tail)`` in keV; fitted (Nelder-Mead) if None,
        with FWHM(E)^2 = noise^2 + Fano * E.
    upper : dict, optional
        Upper bounds on family amplitudes.

    Returns
    -------
    dict
        ``amp`` and ``se`` per family, ``chi2``, ``dof``, ``theta`` (the line shape), the window's ``e_kev``, ``y``,
        ``model`` and per-family ``components``.
    """
    e_all = np.asarray(energy_ev, dtype=np.float64) / 1000.0
    y_all = np.asarray(counts, dtype=np.float64)
    inside = (e_all >= window_kev[0]) & (e_all <= window_kev[1])
    e, y = e_all[inside], y_all[inside]
    bin_kev = float(np.median(np.diff(e_all)))
    weight = 1.0 / np.sqrt(np.maximum(y, 1.0))
    center = float(np.mean(window_kev))
    names = list(families)
    lower_bounds = np.r_[np.zeros(len(names)), -np.inf * np.ones(n_background)]
    upper_bounds = np.r_[[max((upper or {}).get(n, np.inf), 1e-9) for n in names], np.inf * np.ones(n_background)]

    def design(theta):
        offset, noise, fano = theta[0], abs(theta[1]), abs(theta[2])
        tail_fraction, tail_kev = (float(np.clip(theta[3], 0, 0.5)), abs(theta[4])) if len(theta) > 3 else (0.0, 0.05)
        columns = []
        for name in names:
            column = np.zeros_like(e)
            for line_kev, w in families[name]:
                center_kev = line_kev + offset
                sigma = np.sqrt(noise**2 + fano * center_kev) / 2.3548
                column += w * line_response(e, center_kev, sigma, tail_fraction, tail_kev)
            columns.append(column * bin_kev)
        columns += [(e - center) ** p for p in range(n_background)]
        return np.column_stack(columns)

    def solve(theta):
        x = design(theta)
        return lsq_linear(x * weight[:, None], y * weight, bounds=(lower_bounds, upper_bounds), method="bvls").x, x

    def chi2(theta):
        coef, x = solve(theta)
        return float(np.sum(((y - x @ coef) * weight) ** 2))

    fit_shape = shape is None
    if fit_shape:
        theta = minimize(
            chi2, TYPICAL_SHAPE.copy(), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-3, "maxiter": 400}
        ).x
    else:
        theta = np.array([shape[0], abs(shape[1]), abs(shape[2]), *shape[3:]], dtype=np.float64)
    coef, x = solve(theta)
    c2 = float(np.sum(((y - x @ coef) * weight) ** 2))
    dof = int(len(y) - len(coef) - (len(theta) if fit_shape else 0))
    xw = x * weight[:, None]
    se = np.sqrt(np.clip(np.diag(np.linalg.pinv(xw.T @ xw) * max(c2 / max(dof, 1), 1.0)), 0, None))
    n = len(names)
    return {
        "amp": {name: float(c) for name, c in zip(names, coef[:n], strict=True)},
        "se": {name: float(s) for name, s in zip(names, se[:n], strict=True)},
        "chi2": c2,
        "dof": dof,
        "theta": theta,
        "e_kev": e,
        "y": y,
        "model": x @ coef,
        "components": {name: x[:, i] * coef[i] for i, name in enumerate(names)},
    }


def _background_chi2(e_kev, spectrum, window_kev, n_background=3):
    inside = (e_kev >= window_kev[0]) & (e_kev <= window_kev[1])
    x, y = e_kev[inside] - np.mean(window_kev), spectrum[inside]
    weight = 1 / np.sqrt(np.maximum(y, 1))
    design = np.column_stack([x**p for p in range(n_background)])
    coef, *_ = np.linalg.lstsq(design * weight[:, None], y * weight, rcond=None)
    return float(np.sum(((design @ coef - y) * weight) ** 2))


def _physical_shape(theta) -> bool:
    fwhm_ev = float(np.sqrt(theta[1] ** 2 + abs(theta[2]) * 1.74) * 1000)
    return bool(
        np.all(np.isfinite(theta))
        and 55 <= fwhm_ev <= 170
        and abs(theta[0]) <= 0.06
        and (len(theta) < 4 or 0 <= theta[3] <= 0.35)
    )


def _best_offset_fit(e_kev, spectrum, families, window_kev, theta, upper=None):
    best = None
    for offset in OFFSET_GRID_KEV:
        shifted = np.array(theta, dtype=np.float64).copy()
        shifted[0] = shifted[0] + offset
        result = fit_window(e_kev * 1000, spectrum, families, window_kev, shape=shifted, upper=upper)
        if best is None or result["chi2"] < best["chi2"]:
            best = result
    return best


def _nested_z(e_kev, spectrum, test, matrix, window_kev, theta, upper=None, test_kev=None):
    """Likelihood-ratio z of family ``test`` (a one-item dict) against ``matrix`` families in a window.

    Each model gets its best local calibration offset; z is scaled by the fit's reduced chi-square like the parameter
    errors, and a 1% line-shape systematic of the matrix counts within 1.5 FWHM of the line is added in quadrature.
    """
    full = _best_offset_fit(e_kev, spectrum, {**matrix, **test}, window_kev, theta, upper)
    if matrix:
        reduced_chi2 = _best_offset_fit(e_kev, spectrum, matrix, window_kev, theta, upper)["chi2"]
    else:
        reduced_chi2 = _background_chi2(e_kev, spectrum, window_kev)
    name = next(iter(test))
    amp = float(full["amp"][name])
    dchi2 = float(reduced_chi2 - full["chi2"])
    # The likelihood ratio stays correct when a bounded nuisance (a capped sum peak) overlaps the line.
    z_stat = float(np.sqrt(max(dchi2, 0.0) / max(full["chi2"] / max(full["dof"], 1), 1.0)))
    systematic = 0.0
    if matrix and test_kev is not None:
        near = np.abs(full["e_kev"] - test_kev) <= 1.5 * float(_fwhm_kev(test_kev))
        systematic = SHAPE_SYSTEMATIC * float(
            sum(full["components"][m][near].sum() for m in matrix if not m.startswith("PU_"))
        )
    z = amp / np.hypot(amp / z_stat, systematic) if (z_stat > 0 and amp > 0) else 0.0
    return {"amp": amp, "z": float(z), "dchi2": dchi2}


def _window_around(line_kev, half_width_kev, e_max_kev):
    return (max(line_kev - half_width_kev, 0.15), min(line_kev + half_width_kev, e_max_kev - 0.05))


def reference_shape(energy_kev, spectrum, matrix, beam_kv: float = 15.0):
    """Detector line shape fitted on the matrix element with the most counts at its main line, or the typical SDD
    shape if that fit is not physical. Returns ``(theta, source)``."""
    e_kev = np.asarray(energy_kev, dtype=np.float64)
    spectrum = np.asarray(spectrum, dtype=np.float64)

    def peak_counts(element):
        main_kev = line_family(element, beam_kv)[1][0][0]
        return float(spectrum[np.abs(e_kev - main_kev) <= float(_fwhm_kev(main_kev))].sum())

    top = max(matrix, key=peak_counts)
    lines = line_family(top, beam_kv)[1]
    main_kev = lines[0][0]
    half = max(0.35, 4 * float(_fwhm_kev(main_kev)))
    theta = fit_window(e_kev * 1000, spectrum, {f"M_{top}": lines}, (max(main_kev - half, 0.2), main_kev + half))[
        "theta"
    ]
    if _physical_shape(theta):
        return theta, top
    return TYPICAL_SHAPE.copy(), "typical SDD (reference fit not physical)"


def line_test(energy_kev, spectrum, element: str, theta, beam_kv: float = 15.0) -> float:
    """Significance of an element's main line against background only (an unchecked peak identification)."""
    lines = line_family(element, beam_kv)[1]
    main_kev = lines[0][0]
    e_kev = np.asarray(energy_kev, dtype=np.float64)
    window_kev = _window_around(main_kev, max(0.30, 4 * float(_fwhm_kev(main_kev))), e_kev.max())
    return _nested_z(
        e_kev,
        np.asarray(spectrum, dtype=np.float64),
        {f"NV_{element}": lines},
        {},
        window_kev,
        theta,
        test_kev=main_kev,
    )["z"]


def _matrix_lines_and_escapes(e_kev, spectrum, matrix, beam_kv, theta):
    """Fitted counts of every matrix line, and the Si-escape spectrum they must produce."""
    escapes = np.zeros_like(spectrum, dtype=np.float64)
    bin_kev = float(np.median(np.diff(e_kev)))
    parents = []
    for element in matrix:
        lines = line_family(element, beam_kv)[1]
        half = max(0.35, 4 * float(_fwhm_kev(lines[0][0])))
        lo, hi = max(min(e for e, _ in lines) - half, 0.2), min(max(e for e, _ in lines) + half, e_kev.max())
        name = f"M_{element}"
        amp = _best_offset_fit(e_kev, spectrum, {name: lines}, (lo, hi), theta)["amp"][name]
        inside = (e_kev >= lo) & (e_kev <= hi)
        counts = min(amp, float(spectrum[inside].sum()) / max(sum(w for _, w in lines), 1e-9))
        parents += [(element, line_kev, counts * w) for line_kev, w in lines]
    for _, line_kev, n in parents:
        if line_kev > SI_K_EDGE_KEV:
            escape_kev = line_kev - SI_KA_KEV
            sigma = float(_fwhm_kev(escape_kev)) / 2.3548
            gauss = np.exp(-0.5 * ((e_kev - escape_kev) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
            escapes += n * float(si_escape_fraction(line_kev)) * gauss * bin_kev
    return escapes, parents


def _pileup_lines(parents, live_time_s, n_top=3):
    """Predicted sum peaks ``[(energy keV, counts)]`` of the strongest matrix lines (2 x resolving time x rate)."""
    if not live_time_s:
        return []
    top = sorted(parents, key=lambda p: -p[2])[:n_top]
    out = []
    for i, (el1, e1, n1) in enumerate(top):
        for el2, e2, n2 in top[i:]:
            same = (el1, e1) == (el2, e2)
            out.append((e1 + e2, n1 * 2 * PILEUP_RESOLVING_S * (n2 / live_time_s) * (0.5 if same else 1.0)))
    return out


def _spatial_autocorrelation(cube, e_kev, line_kev, bin_px=2):
    fwhm = float(_fwhm_kev(line_kev))
    peak = np.abs(e_kev - line_kev) <= fwhm
    side = (np.abs(e_kev - line_kev) >= 1.8 * fwhm) & (np.abs(e_kev - line_kev) <= 3.0 * fwhm)
    net = cube[:, :, peak].sum(2) - cube[:, :, side].sum(2) * peak.sum() / max(side.sum(), 1)
    ny, nx = (net.shape[0] // bin_px) * bin_px, (net.shape[1] // bin_px) * bin_px
    net = net[:ny, :nx].reshape(ny // bin_px, bin_px, nx // bin_px, bin_px).sum((1, 3)).astype(float)
    net -= net.mean()
    lag1 = (np.mean(net[:, 1:] * net[:, :-1]) + np.mean(net[1:, :] * net[:-1, :])) / 2
    return float(lag1 / max(net.var(), 1e-12))


def _verdict(element, matrix, z_raw, cor, confirm_missing):
    if element in matrix:
        return "real (matrix element)"
    if cor["z"] < 3:
        return "misidentified (artifact or overlap)" if z_raw >= 5 else "not detected"
    if confirm_missing:
        return "misidentified (confirming line absent)"
    if cor["z"] >= 5 and cor["dchi2"] >= 25:
        return "real"
    return "uncertain"


def _audit_once(cube, e_kev, claimed, matrix, live_time_s, beam_kv):
    spectrum = cube.reshape(-1, cube.shape[2]).sum(0).astype(float)
    theta, shape_source = reference_shape(e_kev, spectrum, matrix, beam_kv)
    escapes, parents = _matrix_lines_and_escapes(e_kev, spectrum, matrix, beam_kv, theta)
    pileup = {f"PU_{k}": (e, PILEUP_MAX_FACTOR * n) for k, (e, n) in enumerate(_pileup_lines(parents, live_time_s))}
    corrected = spectrum - escapes
    matrix_lines = {m: line_family(m, beam_kv)[1] for m in matrix}

    def matrix_in(window_kev, exclude):
        return {
            f"M_{m}": lines
            for m, lines in matrix_lines.items()
            if m != exclude and any(window_kev[0] - 0.1 <= e <= window_kev[1] + 0.1 for e, _ in lines)
        }

    def pileup_in(window_kev):
        return {k: [(e, 1.0)] for k, (e, _) in pileup.items() if window_kev[0] - 0.05 <= e <= window_kev[1] + 0.05}

    rows = []
    for element in claimed:
        letter, lines = line_family(element, beam_kv)
        if not lines:
            rows.append({"element": element, "verdict": f"not excitable at {beam_kv:g} kV"})
            continue
        main_kev = lines[0][0]
        window_kev = _window_around(main_kev, max(0.30, 4 * float(_fwhm_kev(main_kev))), e_kev.max())
        test = {f"T_{element}": lines}
        nearby = matrix_in(window_kev, element)
        raw = _nested_z(e_kev, spectrum, test, nearby, window_kev, theta, test_kev=main_kev)
        sums = pileup_in(window_kev)
        cor = _nested_z(
            e_kev,
            corrected,
            test,
            {**nearby, **sums},
            window_kev,
            theta,
            upper={k: pileup[k][1] for k in sums},
            test_kev=main_kev,
        )
        confirm_kev = z_confirm = z_expected = None
        candidates = [(e, w) for e, w in lines[1:] if abs(e - main_kev) > 2 * float(_fwhm_kev(main_kev)) and w >= 0.05]
        if candidates:
            confirm_kev, confirm_weight = max(candidates, key=lambda line: line[1])
            window_c = _window_around(confirm_kev, max(0.25, 3 * float(_fwhm_kev(confirm_kev))), e_kev.max())
            model = matrix_in(window_c, element)
            own = [(e, w) for e, w in lines if e != confirm_kev and window_c[0] - 0.1 <= e <= window_c[1] + 0.1]
            if own:  # the element's other lines in this window must be modelled too
                model[f"R_{element}"] = own
            sums_c = pileup_in(window_c)
            z_confirm = _nested_z(
                e_kev,
                corrected,
                {f"C_{element}": [(confirm_kev, 1.0)]},
                {**model, **sums_c},
                window_c,
                theta,
                upper={k: pileup[k][1] for k in sums_c},
                test_kev=confirm_kev,
            )["z"]
            z_expected = cor["z"] * confirm_weight if cor["z"] > 0 else 0.0
        confirm_missing = z_expected is not None and z_expected >= 4 and (z_confirm is None or z_confirm < 3)
        autocorr = _spatial_autocorrelation(cube, e_kev, main_kev) if min(cube.shape[:2]) >= 4 else float("nan")
        rows.append(
            {
                "element": element,
                "line_family": letter,
                "main_line_kev": round(main_kev, 3),
                "z_raw": round(raw["z"], 1),
                "z_after_artifacts": round(cor["z"], 1),
                "dchi2_after": round(cor["dchi2"], 1),
                "counts_after": round(cor["amp"]),
                "confirming_line_kev": round(confirm_kev, 3) if confirm_kev is not None else None,
                "z_confirm": round(z_confirm, 1) if z_confirm is not None else None,
                "z_confirm_expected": round(z_expected, 1) if z_expected is not None else None,
                "spatial_autocorr": round(autocorr, 2),
                "matrix_lines_in_window": ", ".join(m[2:] for m in nearby) or None,
                "verdict": _verdict(element, matrix, raw["z"], cor, confirm_missing),
            }
        )
    info = {
        "matrix": list(matrix),
        "escape_counts": float(escapes.sum()),
        "total_counts": float(spectrum.sum()),
        "shape_from": shape_source,
        "fwhm_ev_at_1p74_kev": float(np.sqrt(theta[1] ** 2 + abs(theta[2]) * 1.74) * 1000),
    }
    return rows, info


def audit_maps(cube, energy_kev, claimed, matrix, live_time_s: float | None = None, beam_kv: float = 15.0):
    """Which claimed elements does a spectrum image support?

    Every claimed element is first tested against the matrix elements; then every other claim is re-tested with the
    supported claims added to the model, so a claim cannot borrow a neighbouring real element's peak.

    Parameters
    ----------
    cube : array (rows, columns, channels)
        Spectrum image; a single spectrum may be passed as shape (1, 1, channels).
    energy_kev : array
        Channel energies (keV).
    claimed, matrix : list of str
        Elements to test, and the sample's major elements.
    live_time_s : float, optional
        Total live time; without it no pile-up is modelled.
    beam_kv : float
        Beam energy, which decides the excited line families.

    Returns
    -------
    rows : list of dict
        One verdict per claimed element: "real", "real (matrix element)", "not detected", "misidentified (artifact or
        overlap)", "misidentified (confirming line absent)" or "uncertain", with the test statistics.
    info : dict
        Matrix, line-shape source and resolution, escape counts.
    """
    e_kev = np.asarray(energy_kev, dtype=np.float64)
    rows, info = _audit_once(cube, e_kev, claimed, matrix, live_time_s, beam_kv)
    supported = [r["element"] for r in rows if r.get("verdict") == "real" and r["element"] not in matrix]
    if supported:
        retested = []
        for row in rows:
            element = row["element"]
            if element in matrix or "line_family" not in row:
                retested.append(row)
                continue
            model = list(matrix) + [s for s in supported if s != element]
            new = _audit_once(cube, e_kev, [element], model, live_time_s, beam_kv)[0][0]
            new["first_pass_verdict"] = row["verdict"]
            retested.append(new)
        rows = retested
        info["second_pass_model_adds"] = supported
    return rows, info


def load_audit_sample(sample: str):
    """Spectrum image and the element maps the package ships for one sample.

    Returns ``(cube, energy keV, claimed elements, matrix elements, live time s, note)``. The wire's spectrum image is
    the 440 um field of the supplementary wire EDS data (``CLEAR_SUPPLEMENT``, default
    ``data/challenge_supplement``), which covers the fields of the wire's Cu, Nb, Sn, Ta, Si and Ti maps.
    """
    if sample == "polymer":
        folder = sample_dir("polymer") / "fine_area" / "EDS"
        cube = np.load(folder / "eds_spectral_cube_counts.npy", allow_pickle=False)
        energy_kev = np.load(folder / "eds_spectral_energy_eV.npy", allow_pickle=False) / 1000
        live_time_s = float(np.load(folder / "eds_liveTime.npy", allow_pickle=False).sum())
        claimed = ["N", "Ne", "Mg", "Al", "Si", "Sc", "Fe", "Co", "Ni", "Zn", "Rh", "Xe"]
        return cube, energy_kev, claimed, ["Si"], live_time_s, "element maps of the fine-area EDS export"
    if sample == "brass":
        folder = sample_dir("brass") / "EDS"
        cube = np.load(folder / "eds_spectral_cube_counts.npy", allow_pickle=False)
        energy_kev = np.load(folder / "eds_spectral_energy_eV.npy", allow_pickle=False) / 1000
        return cube, energy_kev, ["Cu", "Zn"], ["Cu", "Zn"], None, "element maps of the EDS export"
    if sample == "wire":
        field = SUPPLEMENT / "ring2_440um"
        cube = np.load(field / "spectra.npz", allow_pickle=False)["spectra"].astype(np.float32)
        energy_kev = np.load(field / "energy_nominal_eV.npy", allow_pickle=False).astype(float) / 1000
        live_time_s = float(np.sum(np.load(field / "acquisition_arrays.npz", allow_pickle=False)["liveTime"]))
        note = (
            "maps covered by the supplementary 440 um spectrum image: Cu, Nb, Sn, Ta (60 um maps), Si (700 um map)"
            " and Ti. The 700 um C, O, N and Al maps include mounting resin and polishing residue outside this field."
        )
        return cube, energy_kev, ["Cu", "Nb", "Sn", "Ta", "Si", "Ti"], ["Cu", "Nb", "Sn"], live_time_s, note
    raise ValueError(f"unknown sample {sample!r}")
