"""The check report (the "check" step): what in each sample's data can be trusted, and what cannot.

Every check is a :class:`Check` with a severity: ``error`` (a conclusion built on this would be wrong), ``warn``
(use with care, or relative values only) or ``info`` (context). Sources: the alignment table in
``results/registration.json``, field-of-view checks, metadata and array checks on the exported files, AFM
trace-retrace noise, EDS spectrum checks (sum and escape peaks, line overlaps, excitation), and the element-map audit
in ``results/eds_audit.json`` when it exists.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.signal import find_peaks

from . import align
from .data import RESULTS, extent_from_meta, load, read_meta, sample_dir

SEVERITY_ORDER = {"error": 0, "warn": 1, "info": 2}
SI_K_ALPHA_KEV = 1.740

# Approximate line energies (keV) used to name spectrum peaks.
LINES_KEV = {
    "C Ka": 0.277, "N Ka": 0.392, "O Ka": 0.525, "Cu La": 0.930, "Zn La": 1.012, "Na Ka": 1.041, "Mg Ka": 1.254,
    "Al Ka": 1.487, "Ta Ma": 1.710, "Si Ka": 1.740, "P Ka": 2.013, "Nb La": 2.166, "S Ka": 2.308, "Pb Ma": 2.346,
    "Cl Ka": 2.622, "K Ka": 3.314, "Sn La": 3.444, "Ca Ka": 3.692, "Ti Ka": 4.511, "Cr Ka": 5.415, "Mn Ka": 5.899,
    "Fe Ka": 6.404, "Ni Ka": 7.478, "Cu Ka": 8.048, "Ta La": 8.146, "Zn Ka": 8.639, "Cu Kb": 8.905, "Zn Kb": 9.572,
    "Pb La": 10.551,
}  # fmt: skip
# A line whose companion is missing is probably not the element it looks like.
COMPANIONS = {
    "Sn La": (("Sn Lb1", 3.663),),
    "Nb La": (("Nb Lb1", 2.257),),
    "Pb Ma": (("Pb La", 10.551),),
    "Ta Ma": (("Ta La", 8.146),),
}
OVERLAPS = (("Ta Ma", "Si Ka"), ("Ta La", "Cu Ka"), ("Pb Ma", "S Ka"), ("Zn La", "Na Ka"), ("Cu Kb", "Zn Ka"))
K_EDGE_KEV = {"Nb": 18.99, "Sn": 29.20, "Ta": 67.42, "Ag": 25.51, "Mo": 20.00, "Pb": 88.0}
EDS_CUBES = {"brass": "EDS/eds_spectral_cube_counts.npy", "polymer": "fine_area/EDS/eds_spectral_cube_counts.npy"}
# Derived arrays whose sidecars name their reference grid in words only (the package's registration notes).
DOCUMENTED_REFERENCE_GRID = {
    "brass": (
        "_on_sem_grid",
        "_feature_aligned_to_sem",
        "bsd_coordinate_overlap_mask",
        "bsd_height_on_afm_coordinate_grid",
        "afm_coordinate_overlap_mask",
    ),
    "polymer": (
        "afm_nominal_overlap_mask",
        "fire_nominal_overlap_mask",
        "broad_area_afm_nominal_overlap_mask",
        "fine_area/EDS/eds_",
    ),
}


@dataclass
class Check:
    id: str
    severity: str
    target: str
    message: str
    evidence: dict = field(default_factory=dict)


def _arrays(sample: str) -> list[str]:
    base = sample_dir(sample)
    paths = (str(p.relative_to(base)) for p in sorted(base.rglob("*")) if p.suffix.lower() in (".tif", ".tiff", ".npy"))
    return [p for p in paths if not p.startswith("native_experiment")]


def _lag1_autocorrelation(image) -> float:
    a, b = image[:, :-1], image[:, 1:]
    ok = np.isfinite(a) & np.isfinite(b)
    x, y = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def _remove_plane(z):
    ok = np.isfinite(z)
    yy, xx = np.mgrid[0 : z.shape[0], 0 : z.shape[1]]
    design = np.stack([xx[ok], yy[ok], np.ones(ok.sum())], 1)
    coef, *_ = np.linalg.lstsq(design, z[ok], rcond=None)
    return z - (coef[0] * xx + coef[1] * yy + coef[2])


def metadata_checks(sample: str) -> list[Check]:
    """Empty arrays, missing extents, misleading units, empty or structureless element maps, package integrity."""
    out = []
    paths = _arrays(sample)
    for path in paths:
        channel = load(sample, path)
        array = channel.data
        if array.ndim != 2:
            continue
        finite = np.isfinite(array)
        if not finite.any():
            out.append(
                Check("EMPTY-ARRAY", "error", path, "array is entirely NaN: unusable", {"shape": list(array.shape)})
            )
            continue
        if finite.mean() < 0.999:
            out.append(Check("NAN-PIXELS", "info", path, f"{(1 - finite.mean()) * 100:.2f}% NaN pixels"))
        if extent_from_meta(channel.meta, array.shape) is None:
            documented = any(pattern in path for pattern in DOCUMENTED_REFERENCE_GRID.get(sample, ()))
            if channel.extent is not None or documented:
                out.append(
                    Check(
                        "NO-EXTENT", "info", path, "sidecar has no extent; inherited from its documented reference grid"
                    )
                )
            elif not path.endswith(".npy") or "mask" in path:
                out.append(Check("NO-EXTENT", "warn", path, "no physical extent available"))
        units = channel.meta.get("units") or channel.meta.get("signal_units") or ""
        peak = float(np.nanmax(array))
        if isinstance(units, str) and "%" in units and peak < 1e-3:
            message = f"labelled '%' but the largest value is {peak:.2e}: not a concentration, use relative values only"
            out.append(Check("UNITS-PERCENT", "warn", path, message))
        if re.search(r"(element_map|eds_[A-Z][a-z]?_)", path) and "on_sem_grid" not in path:
            if peak <= 0 or (array > 0.05 * peak).mean() < 0.005:
                out.append(Check("EMPTY-MAP", "warn", path, "element map is (nearly) empty", {"max": peak}))
            else:
                lag1 = _lag1_autocorrelation(array)
                if lag1 < 0.05:
                    message = (
                        f"no spatial contrast (lag-1 autocorrelation {lag1:.3f}): a spurious identification or a "
                        "spatially uniform signal such as the substrate; carries no spatial information"
                    )
                    out.append(Check("NO-SPATIAL-CONTRAST", "warn", path, message, {"lag1": lag1}))
    package = sample_dir(sample).parents[1]
    readme = package / "README.md"
    if readme.exists() and "SHA256SUMS" in readme.read_text() and not (package / "SHA256SUMS.txt").exists():
        out.append(
            Check(
                "NO-CHECKSUMS",
                "warn",
                "package",
                "README references SHA256SUMS.txt, which is not shipped: integrity unverifiable",
            )
        )
    starter = next(iter(sorted(package.glob("*Starter.ipynb"))), None)  # the starter notebook shipped with the data
    if starter is not None:
        for folder in sorted(set(re.findall(r"ROOT / 'data' / '([^']+)'", starter.read_text()))):
            if not (package / "data" / folder).exists():
                out.append(
                    Check(
                        "STARTER-PATHS",
                        "warn",
                        "starter notebook",
                        f"references data/{folder}/, which is not in this package",
                    )
                )
    flags = {}
    for path in paths:
        meta = read_meta(sample, path)
        for key in ("region_info", "source_region_info"):
            if isinstance(meta.get(key), dict) and "regionIsCorrelated" in meta[key]:
                flags[path] = bool(meta[key]["regionIsCorrelated"])
        if "region_is_correlated_flag" in meta:
            flags[path] = bool(meta["region_is_correlated_flag"])
    if flags:
        message = (
            f"{sum(flags.values())} of {len(flags)} channels carry regionIsCorrelated = true; "
            "the rest rely on stage coordinates only"
        )
        out.append(
            Check("CORRELATION-FLAGS", "info", "sidecars", message, {"correlated": [k for k, v in flags.items() if v]})
        )
    return out


def afm_checks(sample: str) -> tuple[list[Check], dict]:
    """Trace-retrace noise of every AFM height channel, and the FIRE calibration status."""
    out, table = [], {}
    paths = _arrays(sample)
    for path in paths:
        name = path.rsplit("/", 1)[-1]
        if "retrace" in path or not path.endswith(".tif") or "aligned" in name:
            continue
        if not re.search(r"(afm_(height|topography)|fire_topography)", name):
            continue
        partner = path.replace("_trace", "_retrace")
        if partner == path or partner not in paths:
            continue
        trace, retrace = load(sample, path).data, load(sample, partner).data
        if trace.shape != retrace.shape:
            continue
        trace, retrace = _remove_plane(trace), _remove_plane(retrace)
        noise_um = float(np.nanstd(trace - retrace) / np.sqrt(2))
        spread_um = float(np.nanstd(trace))
        snr = spread_um / max(noise_um, 1e-12)
        trust = "high" if snr >= 3 else ("medium" if snr >= 1.5 else "low")
        table[path] = {"height_sd_nm": spread_um * 1e3, "noise_nm": noise_um * 1e3, "snr": snr, "trust": trust}
        if trust == "low":
            message = (
                f"trace-retrace noise {noise_um * 1e3:.1f} nm against a height spread of {spread_um * 1e3:.1f} nm "
                f"(SNR {snr:.2f}): untrusted height"
            )
            out.append(Check("AFM-NOISE", "error", path, message, table[path]))
        elif trust == "medium":
            out.append(Check("AFM-NOISE", "warn", path, f"modest signal-to-noise ratio {snr:.2f}", table[path]))
    for path in paths:
        if "fire_stiffness" in path or "fire_adhesion" in path:
            message = (
                "deflection sensitivity stored as uncalibrated: FIRE stiffness and adhesion are ordinal (rank) values "
                "only; the stiffness sign was unreliable in the FIRE benchmark supplied with the data"
            )
            out.append(Check("FIRE-UNCALIBRATED", "warn", path, message))
            break
    return out, table


def eds_spectrum_checks(spectrum, energy_ev, label: str) -> list[Check]:
    """Name the peaks of a summed spectrum; flag sum and escape peaks, ambiguous overlaps and undetected carbon."""
    spectrum = np.asarray(spectrum, float)
    index, _ = find_peaks(spectrum, prominence=0.002 * spectrum.max())
    index = index[energy_ev[index] > 150]
    peaks = [(float(energy_ev[i]) / 1000, float(spectrum[i])) for i in index]
    strong = sorted(peaks, key=lambda p: -p[1])[:4]

    def net_counts(center_kev, width_ev=110.0):
        window = np.flatnonzero(np.abs(energy_ev - center_kev * 1000) <= width_ev / 2)
        n = len(window)
        if n == 0 or window[0] - n < 0 or window[-1] + n >= len(spectrum):
            return np.nan
        side = 0.5 * (spectrum[window[0] - n : window[0]].sum() + spectrum[window[-1] + 1 : window[-1] + 1 + n].sum())
        return float(spectrum[window].sum() - side)

    out = []
    for energy, counts in peaks:
        names = [k for k, v in LINES_KEV.items() if abs(v - energy) <= 0.05]
        sum_of = [e for e, c in strong if abs(2 * e - energy) < 0.04 and c > 20 * counts]
        escape_of = [e for e, c in strong if abs((e - SI_K_ALPHA_KEV) - energy) < 0.04 and c > 20 * counts]
        missing = [
            companion for name in names for companion, e_companion in COMPANIONS.get(name, ())
            if e_companion * 1000 < energy_ev[-1] and not net_counts(e_companion) > 0.1 * max(net_counts(energy), 1)
        ]  # fmt: skip
        if sum_of and missing:
            message = (
                f"peak at {energy:.3f} keV is a pile-up sum peak, not {', '.join(names) or 'an element'} "
                f"(missing companion lines: {', '.join(missing)})"
            )
            out.append(Check("EDS-SUM-PEAK", "warn", label, message, {"energy_kev": energy}))
        elif sum_of:
            out.append(
                Check(
                    "EDS-SUM-PEAK",
                    "info",
                    label,
                    f"peak at {energy:.3f} keV coincides with the sum peak of {sum_of[0]:.3f} keV",
                )
            )
        if escape_of:
            out.append(
                Check(
                    "EDS-ESCAPE-PEAK",
                    "info",
                    label,
                    f"peak at {energy:.3f} keV may be the Si escape peak of {escape_of[0]:.3f} keV",
                )
            )
        if any(a in names and b in names for a, b in OVERLAPS):
            message = (
                f"peak at {energy:.3f} keV is ambiguous between {' and '.join(names)}: "
                "needs a model fit or companion lines"
            )
            out.append(Check("EDS-OVERLAP", "warn", label, message))
    carbon_fraction = float(spectrum[(energy_ev > 150) & (energy_ev < 450)].sum() / spectrum.sum())
    if carbon_fraction < 1e-3:
        message = (
            f"the C K-alpha region holds {carbon_fraction:.1e} of the counts: "
            "carbon is effectively undetected (window limit)"
        )
        out.append(Check("EDS-LOW-ENERGY", "info", label, message))
    return out


def eds_excitation_checks(sample: str, beam_kv: float) -> list[Check]:
    """Elements whose K lines the beam cannot excite, and the Si K / Ta M overlap on the wire."""
    present = set()
    for path in _arrays(sample):
        match = re.search(r"eds_([A-Z][a-z]?)_|element_map_Z\d+_([A-Z][a-z]?)", path)
        if match:
            present.add(match.group(1) or match.group(2))
    out = []
    for element in sorted(present):
        if element in K_EDGE_KEV and K_EDGE_KEV[element] > beam_kv:
            message = (
                f"{element} K lines are not excited at {beam_kv:.0f} kV (K edge {K_EDGE_KEV[element]} keV): "
                "the map is built from L or M lines"
            )
            out.append(Check("EDS-EXCITATION", "info", f"{element} maps", message))
    if {"Si", "Ta"} <= present or ("Si" in present and sample == "wire"):
        message = "Si K-alpha (1.740 keV) overlaps Ta M-alpha (1.710 keV): 'Si' near a Ta barrier may be Ta"
        out.append(Check("EDS-OVERLAP", "warn", "Si maps", message))
    return out


def eds_map_checks(sample: str, path=None) -> list[Check]:
    """Shipped element maps whose element the sample's own spectrum does not support (``results/eds_audit.json``)."""
    path = path or RESULTS / "eds_audit.json"
    if not path.exists():
        return [Check("EDS-MAP", "info", f"{sample} EDS maps", "element-map audit not run (scripts/run_eds_audit.py)")]
    report = json.loads(path.read_text()).get(sample)
    if not report:
        return []
    out, unsupported = [], []
    for row in report["rows"]:
        verdict = row.get("verdict", "")
        element = row["element"]
        evidence = {k: row.get(k) for k in ("z_raw", "z_after_artifacts", "z_confirm", "spatial_autocorr")}
        if sample == "wire" and element == "Ta":
            unsupported.append(element)
            message = (
                "element map not supported by the spectrum. The mapped 'Ta M-alpha' peak is the Si escape peak of "
                "Sn L-alpha (dedicated analysis). Generic test at 15 kV: residual counts at Ta L-alpha on the "
                "Cu K-alpha "
                f"flank (z = {row.get('z_after_artifacts')}), but the confirming Ta L-beta line is absent "
                f"(z = {row.get('z_confirm')}); do not interpret this map"
            )
            out.append(Check("EDS-MAP", "warn", f"{sample} EDS map Ta", message, evidence))
        elif not verdict.startswith("real"):
            unsupported.append(element)
            message = (
                f"element map not supported by the spectrum ({verdict}; main line z = {row.get('z_after_artifacts')} "
                "after removing escape and pile-up peaks); do not interpret this map"
            )
            out.append(Check("EDS-MAP", "warn", f"{sample} EDS map {element}", message, evidence))
    supported = len(report["rows"]) - len(unsupported)
    summary = f"{supported} of {len(report['rows'])} shipped element maps supported by the spectrum"
    out.append(
        Check(
            "EDS-MAP",
            "info",
            f"{sample} EDS maps",
            summary + (f"; unsupported: {', '.join(unsupported)}" if unsupported else ""),
        )
    )
    return out


def alignment_checks(sample: str, offsets: dict) -> list[Check]:
    """Control pairs that are not co-registered, stage offsets above 1 um, similarity models, untrusted alignments."""
    out = []
    for pair in align.PAIRS[sample]:
        row = offsets.get(pair.name)
        if row is None:
            continue
        magnitude = float(np.hypot(*row["offset_um"]))
        sigma = max(row["sigma_um"])
        dx, dy = row["offset_um"]
        if pair.control:
            if magnitude >= max(3 * sigma, 2 * pair.fine_px_um, 0.1):
                message = (
                    f"channels assumed co-registered are offset by {magnitude:.2f} um ({dx:+.2f}, {dy:+.2f}): "
                    "stage drift between scans"
                )
                out.append(Check("ALIGN-DRIFT", "warn", pair.name, message))
            continue
        if magnitude > 1.0:
            message = (
                f"stage coordinates are off by {magnitude:.1f} um ({dx:+.2f}, {dy:+.2f}); "
                f"use the registered offset (sigma {sigma:.2f} um, trust {row['trust']})"
            )
            out.append(Check("ALIGN-OFFSET", "warn" if row["trust"] != "low" else "error", pair.name, message))
        similarity = row.get("similarity") or {}
        if similarity.get("preferred"):
            sd = np.sqrt(np.clip(np.diag(np.asarray(similarity["cov"])), 0, None))
            message = (
                f"translation is not enough: scale differs by {100 * (similarity['scale'] - 1):+.2f}% "
                f"(sigma {100 * sd[2]:.2f}%) and "
                f"rotation by {similarity['rot_deg']:+.2f} degrees (sigma {sd[3]:.2f}); use the similarity transform"
            )
            out.append(Check("ALIGN-SIMILARITY", "warn", pair.name, message))
        if row["trust"] == "low":
            message = (
                f"alignment not trustworthy (best NCC {row['ncc_registered']:.2f}): "
                "the channels may share no features, "
                "or the scan-size metadata may be wrong"
            )
            out.append(Check("ALIGN-UNTRUSTED", "error", pair.name, message))
    return out


def field_of_view_checks(fov_results: list[dict]) -> list[Check]:
    out = []
    for result in fov_results:
        if result["mismatch"]:
            best, nominal = result["best"], result["nominal"]
            message = (
                "scan-size metadata inconsistent with the content: "
                f"the best field-of-view factor is {best['factor']:.2f} "
                f"({best['fov_um']:.1f} um; NCC {best['ncc']:.2f} against {nominal['ncc']:.2f} at the stated size)"
            )
            out.append(Check("FOV-MISMATCH", "error", result["moving"], message, {"best": best}))
    return out


def build_report(sample: str, with_field_of_view: bool = True) -> dict:
    """The check report of one sample: alignment table, field-of-view checks, AFM quality, and every check."""
    checks = metadata_checks(sample)
    afm, afm_table = afm_checks(sample)
    checks += afm
    beam_kv = 15.0
    if sample in EDS_CUBES:
        cube = load(sample, EDS_CUBES[sample])
        energy_ev = np.asarray(load(sample, EDS_CUBES[sample].replace("cube_counts", "energy_eV")).data)
        if sample == "brass":
            beam_kv = cube.meta["static_metadata"]["beamVoltage"] / 1000
        checks += eds_spectrum_checks(np.asarray(cube.data, float).sum((0, 1)), energy_ev, EDS_CUBES[sample])
    checks += eds_excitation_checks(sample, beam_kv)
    checks += eds_map_checks(sample)
    offsets = align.load_offsets(sample)
    checks += alignment_checks(sample, offsets)
    fov = align.run_field_of_view_checks(sample) if with_field_of_view else []
    checks += field_of_view_checks(fov)
    checks.sort(key=lambda c: (SEVERITY_ORDER[c.severity], c.id))
    alignment = [
        {"pair": r["pair"], "offset_um": r["offset_um"], "sigma_um": r["sigma_um"], "trust": r["trust"],
         "model": "similarity" if (r.get("similarity") or {}).get("preferred") else "translation"}
        for r in offsets.values()
    ]  # fmt: skip
    return {
        "sample": sample,
        "summary": {s: sum(c.severity == s for c in checks) for s in ("error", "warn", "info")},
        "alignment": alignment,
        "field_of_view": fov,
        "afm_quality": afm_table,
        "checks": [asdict(c) for c in checks],
    }


def to_markdown(reports: list[dict]) -> str:
    """A short readable summary of the check reports: alignment, field of view, AFM quality, errors and warnings."""
    lines = [
        "# Data checks",
        "",
        "Offsets: a feature at stage position p in the fixed channel sits at p + offset in the moving channel.",
        "",
    ]
    lines += ["## Alignment", "", "| Pair | Offset (um) | Sigma (um) | Model | Trust |", "|---|---|---|---|---|"]
    for report in reports:
        for row in report["alignment"]:
            (dx, dy), (sx, sy) = row["offset_um"], row["sigma_um"]
            lines.append(
                f"| {row['pair']} | ({dx:+.2f}, {dy:+.2f}) | ({sx:.2f}, {sy:.2f}) | {row['model']} | {row['trust']} |"
            )
    lines += [
        "",
        "## Field of view",
        "",
        "| Check | Best factor | NCC at best | NCC as stated | Mismatch |",
        "|---|---|---|---|---|",
    ]
    for report in reports:
        for f in report["field_of_view"]:
            nominal = f["nominal"]["ncc"] if f["nominal"] else float("nan")
            lines.append(
                f"| {f['name']} | {f['best']['factor']:.2f} ({f['best']['fov_um']:.1f} um) | {f['best']['ncc']:.2f} "
                f"| {nominal:.2f} | {'yes' if f['mismatch'] else 'no'} |"
            )
    lines += [
        "",
        "## AFM quality",
        "",
        "| Sample | Channel | Height SD (nm) | Noise (nm) | SNR | Trust |",
        "|---|---|---|---|---|---|",
    ]
    for report in reports:
        for path, q in report["afm_quality"].items():
            lines.append(
                f"| {report['sample']} | {path} | {q['height_sd_nm']:.1f} | {q['noise_nm']:.1f} "
                f"| {q['snr']:.2f} | {q['trust']} |"
            )
    lines += [
        "",
        "## Errors and warnings",
        "",
        "| Sample | Severity | Check | Target | Message |",
        "|---|---|---|---|---|",
    ]
    for report in reports:
        for c in report["checks"]:
            if c["severity"] != "info":
                lines.append(f"| {report['sample']} | {c['severity']} | {c['id']} | {c['target']} | {c['message']} |")
    lines += ["", "Information-level checks are listed in results/checks.json."]
    return "\n".join(lines) + "\n"
