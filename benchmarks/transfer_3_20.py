"""Transfer to challenge 3.20, "Trust the field": physics-predicted noise decides when a holography measurement is done.

The task (DL4EM/michack3-trustworthy-holography, MIT licence): an off-axis electron-holography phase measurement, the
right-minus-left mean phase in two fixed rectangles, from sequential object/reference frame pairs. At looks of 4, 8 and
16 pairs a policy accepts (the error must stay within 0.03 rad), acquires more, or declares the case invalid. The
organisers' quality gate uses a Student-t interval from the sample spread with a Bonferroni correction; with 3 degrees
of freedom at the first look it accepts almost nothing.

What carries over from CLEAR is the Recommend step's logic: predict the noise from physics, plan the measurement from
it, and check the prediction against the data before trusting it.
- Shot noise fixes the per-pair spread with no fitted parameter. For I = c (1 + V cos(k.x + phi)) with Poisson counts,
  linearising the sideband phase gives sigma = 2 ||h * r|| / (V sqrt(c)), with h the Fourier aperture's kernel and r the
  +-1/area rectangle-difference functional, both fixed by the protocol; c and V are read from the first look.
- The look n* = min{n in 4, 8, 16 : q sigma / sqrt(n) <= tol} depends only on (c, V), which are ancillary to the phase
  noise, so the interval at n* needs no multiplicity correction. q is a conformal quantile from our own simulations
  (seeds 20000+, disjoint from the organisers' validation 100+ and test 10000+ seeds). If 16 pairs cannot reach the
  tolerance, the case is flagged at the first look.
- Shipped policy ("physics prior"): the physics value is a prior on the noise variance (scaled inverse chi-square with
  6 degrees of freedom), so data noisier than the physics allows (drift, wrong dose) delay or refuse acceptance. The
  plug-in variant without this safeguard is reported as an ablation.

Protocol (fixed in the research version, Dec 16, 2026, and unchanged here): the organisers' reconstruction, estimate,
measurement and metrics code on their six validation and six test scenes; 300 stress scenes with random counts
(1-100) and visibility (0-0.5); three sets of 300 scenes with frame drift the physics does not model (0.02, 0.04 and
0.06 rad per pair); and, when downloaded, 38 real K2 vacuum hologram pairs (HoloDenoiser, Zenodo 22226804, CC BY 4.0)
that test the shot-noise law on a real detector.

Setup: clone the starter into data/public/transfer_3_20/ (for the vacuum check also run its downloader there,
python -m holo_challenge.download, 81 MB). Writes results/transfer_3_20.json and results/transfer_3_20_scenes.csv.gz.
About one minute with eight processes.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np
import pandas as pd
from scipy.stats import chi2, t

from clear_microscopy.data import PROJECT, RESULTS

STARTER = PROJECT / "data" / "public" / "transfer_3_20" / "michack3-trustworthy-holography"
VACUUM = STARTER / "data" / "public"
LOOKS = (4, 8, 16)
TOLERANCE_RAD = 0.03
ALPHA = 0.05
VISIBILITY_FLOOR = 0.08  # the organisers' unwrap-safety floor, unchanged
PRIOR_DOF = 6.0
Z_95 = 1.959964
SCENES = [(2, 0.35), (5, 0.35), (15, 0.35), (50, 0.35), (15, 0.0), (50, 0.04)]  # the organisers' (counts, visibility)
SPLIT_START = {"validation": 100, "test": 10000}
CALIBRATION_START, STRESS_START = 20000, 50000
DRIFTS_RAD = (0.02, 0.04, 0.06)


def starter():
    """The organisers' package, imported from the cloned starter."""
    if str(STARTER / "src") not in sys.path:
        sys.path.insert(0, str(STARTER / "src"))
    from holo_challenge import core, synthetic

    return core, synthetic


def aperture(shape=(128, 128), radius: int = 8):
    """The cosine-tapered Fourier aperture of the organisers' sideband filter, centred at DC after demodulation."""
    h, w = shape
    d = np.hypot((np.fft.fftfreq(h) * h)[:, None], (np.fft.fftfreq(w) * w)[None, :])
    taper = 0.5 * (1 + np.cos(np.pi * (d - radius / 2) / (radius / 2)))
    return np.where(d <= radius / 2, 1.0, np.where(d < radius, taper, 0.0))


def rectangle_difference(shape=(128, 128)):
    """The protocol's measurement as a linear functional: mean phase in the right rectangle minus the left one."""
    h, w = shape
    r = np.zeros(shape)
    right = (slice(h // 3, 2 * h // 3), slice(5 * w // 8, 7 * w // 8))
    left = (slice(h // 3, 2 * h // 3), slice(w // 8, 3 * w // 8))
    r[right] = 1.0 / r[right].size
    r[left] = -1.0 / r[left].size
    return r


@cache
def kappa(shape=(128, 128), radius: int = 8) -> float:
    """sigma_pair V sqrt(c) for the protocol's measurement: 2 ||h * r|| (object and reference shot noise)."""
    g = np.fft.ifft2(np.fft.fft2(rectangle_difference(shape)) * aperture(shape, radius)).real
    return float(2 * np.sqrt(np.sum(g**2)))


def predicted_sigma(counts, visibility):
    """Per-pair standard deviation of the measurement predicted from shot noise (rad)."""
    v = np.maximum(np.asarray(visibility, float), 1e-6)
    return kappa() / (v * np.sqrt(np.maximum(np.asarray(counts, float), 1e-6)))


def simulate_drift(seed: int, *, counts: float, visibility: float, drift_sd: float, pairs: int = 16, size: int = 128):
    """The organisers' procedural scene plus a random phase tilt per object frame (stage or biprism drift).

    The tilt makes each pair's measurement jitter by ``drift_sd`` while the truth is unchanged, so the noise exceeds
    shot noise and the physics model is wrong on purpose.
    """
    rng = np.random.default_rng(seed)
    y, x = np.indices((size, size)) / size
    phase = (0.25 + 0.15 * rng.random()) * np.sin(2 * np.pi * x + rng.uniform(-0.3, 0.3))
    phase += 0.12 * np.sin(2 * np.pi * y) * np.cos(2 * np.pi * x)
    background = 0.12 * np.cos(2 * np.pi * y) + 0.07 * np.sin(2 * np.pi * x)
    carrier = 2 * np.pi * 28 * x
    tilts = rng.normal(0.0, 2 * drift_sd, pairs)  # the right-minus-left of tilt (x - 0.5) is tilt / 2
    objects = np.stack(
        [rng.poisson(counts * (1 + visibility * np.cos(carrier + background + phase + a * (x - 0.5)))) for a in tilts]
    ).astype(np.float32)
    reference = counts * (1 + visibility * np.cos(carrier + background))
    references = rng.poisson(reference, size=(pairs, size, size)).astype(np.float32)
    return objects, references, phase


def record(objects, references, truth=None, keep_maps: bool = False) -> dict:
    """Per-pair measurement, visibility and counts from the organisers' reconstruction; phase maps at each look."""
    core, _ = starter()
    measurements, visibility, counts, phases, maps = [], [], [], [], {}
    for k in range(len(objects)):
        result = core.reconstruct(objects[k], references[k])
        measurements.append(core.measurement(result.phase))
        visibility.append(result.visibility)
        counts.append(0.5 * (float(objects[k].mean()) + float(references[k].mean())))
        if keep_maps:
            phases.append(result.phase)
            if k + 1 in LOOKS:
                maps[k + 1] = np.mean(phases, axis=0)
    out = {"m": np.array(measurements), "vis": np.array(visibility), "counts": np.array(counts), "maps": maps}
    if truth is not None:
        out["truth"] = float(core.measurement(truth))
        out["truth_map"] = truth if keep_maps else None
    return out


def random_scene(i: int, start: int, drift_sd: float = 0.0) -> dict:
    """One scene with log-uniform counts in 1-100 and uniform visibility in 0-0.5."""
    rng = np.random.default_rng(start + 7919 * i)
    counts = float(np.exp(rng.uniform(np.log(1.0), np.log(100.0))))
    visibility = float(rng.uniform(0.0, 0.5))
    if drift_sd > 0:
        objects, references, truth = simulate_drift(start + i, counts=counts, visibility=visibility, drift_sd=drift_sd)
    else:
        _, synthetic = starter()
        objects, references, truth = synthetic.simulate(start + i, counts=counts, visibility=visibility)
    rec = record(objects, references, truth)
    rec.update(counts_true=counts, vis_true=visibility, seed=start + i)
    return rec


def scene_set(n: int, start: int, drift_sd: float = 0.0) -> list[dict]:
    workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(random_scene, range(n), [start] * n, [drift_sd] * n, chunksize=8))


def first_look_inputs(rec: dict, n0: int = LOOKS[0]) -> tuple[float, float]:
    """(c, V) from the first look only, as the policy sees them."""
    return float(np.mean(rec["counts"][:n0])), float(np.median(rec["vis"][:n0]))


def calibrate(recs: list[dict]) -> dict:
    """Check the zero-parameter noise prediction and fit the conformal quantile q on our own simulations.

    Score per scene and look: |mean_n - truth| sqrt(n) / sigma_hat, over the scene-looks where acceptance is possible
    (1.5 sigma_hat / sqrt(n) <= tolerance); q is the finite-sample conformal (1 - alpha) quantile.
    """
    scores, ratio = [], []
    for rec in recs:
        c, v = first_look_inputs(rec)
        s_hat = float(predicted_sigma(c, v))
        if v >= VISIBILITY_FLOOR:
            ratio.append(float(np.sqrt(np.mean((rec["m"] - rec["truth"]) ** 2))) / s_hat)
        for n in LOOKS:
            se = s_hat / np.sqrt(n)
            if v >= VISIBILITY_FLOOR and 1.5 * se <= TOLERANCE_RAD:
                scores.append(abs(rec["m"][:n].mean() - rec["truth"]) / se)
    scores = np.sort(np.array(scores))
    rank = int(np.ceil((len(scores) + 1) * (1 - ALPHA))) - 1
    ratio = np.array(ratio)
    return {
        "q": float(scores[min(rank, len(scores) - 1)]),
        "q_gauss": Z_95,
        "n_scores": int(len(scores)),
        "kappa": kappa(),
        "sd_ratio_median": float(np.median(ratio)),
        "sd_ratio_p10": float(np.percentile(ratio, 10)),
        "sd_ratio_p90": float(np.percentile(ratio, 90)),
        "n_scenes": int(len(ratio)),
    }


def t_estimate(m, vis, planned_looks: int = len(LOOKS)) -> dict:
    """The organisers' estimate() on precomputed pair measurements (the same formula)."""
    half = float(t.ppf(1 - ALPHA / (2 * planned_looks), len(m) - 1) * np.std(m, ddof=1) / np.sqrt(len(m)))
    v = float(np.median(vis))
    decision = "invalid" if v < VISIBILITY_FLOOR else "accept" if half <= TOLERANCE_RAD else "acquire_more"
    return {"estimate_rad": float(np.mean(m)), "half_width_rad": half, "visibility": v, "decision": decision}


def policy_baseline(rec: dict, kind: str) -> dict:
    """``always_4`` and ``always_16`` accept everything; ``quality_gate`` is the organisers' sequential t-rule."""
    m, vis = rec["m"], rec["vis"]
    if kind in ("always_4", "always_16"):
        n = 4 if kind == "always_4" else 16
        return t_estimate(m[:n], vis[:n]) | {"decision": "accept", "n": n, "reason": "control"}
    for n in LOOKS:
        e = t_estimate(m[:n], vis[:n])
        if e["decision"] != "acquire_more":
            return e | {"n": n, "reason": "weak_sideband" if e["decision"] == "invalid" else "width_threshold"}
    return e | {"n": LOOKS[-1], "decision": "invalid", "reason": "precision_budget_exhausted"}


def flag(m, vis, n: int, q: float, s_hat: float, reason: str) -> dict:
    """Invalid at look n, reporting the wider of the physics and t intervals (the linear shot-noise model
    underestimates the spread exactly where cases get flagged, at low signal where the phase wraps)."""
    e = t_estimate(m[:n], vis[:n])
    return {
        "estimate_rad": e["estimate_rad"],
        "half_width_rad": max(q * s_hat / np.sqrt(n), e["half_width_rad"]),
        "visibility": float(np.median(vis[:n])),
        "decision": "invalid",
        "n": n,
        "reason": reason,
        "sigma_pred": s_hat,
    }


def policy_physics_prior(rec: dict, q: float, prior_dof: float = PRIOR_DOF, min_accept: int = 8) -> dict:
    """Physics as a prior on the noise variance: sigma^2 ~ scaled-inv-chi2(prior_dof, sigma_phys^2).

    After n pairs the posterior scale is (nu0 sigma_phys^2 + (n - 1) s^2) / (nu0 + n - 1) and the interval uses
    Student-t with nu0 + n - 1 degrees of freedom, scaled by the conformal factor q / 1.96.
    """
    m, vis = rec["m"], rec["vis"]
    c, v = first_look_inputs(rec)
    s_hat = float(predicted_sigma(c, v))
    if v < VISIBILITY_FLOOR:
        return flag(m, vis, LOOKS[0], q, s_hat, "weak_sideband")
    inflation = q / Z_95
    best_possible = inflation * t.ppf(1 - ALPHA / 2, prior_dof + LOOKS[-1] - 1) * s_hat / np.sqrt(LOOKS[-1])
    if best_possible > TOLERANCE_RAD:
        return flag(m, vis, LOOKS[0], q, s_hat, "precision_unreachable")
    for n in LOOKS:
        x = m[:n]
        dof = prior_dof + n - 1
        s_post = np.sqrt((prior_dof * s_hat**2 + (n - 1) * np.var(x, ddof=1)) / dof)
        half = float(inflation * t.ppf(1 - ALPHA / 2, dof) * s_post / np.sqrt(n))
        if half <= TOLERANCE_RAD and n >= min_accept:
            return {
                "estimate_rad": float(x.mean()),
                "half_width_rad": half,
                "visibility": v,
                "decision": "accept",
                "n": n,
                "reason": "physics_prior",
                "sigma_pred": s_hat,
            }
        at_16 = inflation * t.ppf(1 - ALPHA / 2, prior_dof + LOOKS[-1] - 1) * s_post / np.sqrt(LOOKS[-1])
        if n < LOOKS[-1] and at_16 > 1.5 * TOLERANCE_RAD:  # the data say even 16 pairs will not be enough
            return flag(m, vis, n, q, s_hat, "precision_unreachable_data")
    return flag(m, vis, LOOKS[-1], q, s_hat, "precision_budget_exhausted")


def policy_physics_plugin(rec: dict, q: float, check_level: float = 0.01) -> dict:
    """Ablation: the physics value plugged in, with a chi-square consistency check and fallback to the t-rule."""
    m, vis = rec["m"], rec["vis"]
    c, v = first_look_inputs(rec)
    s_hat = float(predicted_sigma(c, v))
    if v < VISIBILITY_FLOOR:
        return flag(m, vis, LOOKS[0], q, s_hat, "weak_sideband")
    plan = next((n for n in LOOKS if q * s_hat / np.sqrt(n) <= TOLERANCE_RAD), None)
    if plan is None:
        return flag(m, vis, LOOKS[0], q, s_hat, "precision_unreachable")
    x = m[:plan]
    if (plan - 1) * np.var(x, ddof=1) / s_hat**2 > chi2.ppf(1 - check_level, plan - 1):
        for n in [k for k in LOOKS if k >= plan]:
            e = t_estimate(m[:n], vis[:n])
            if e["decision"] != "acquire_more":
                reason = "fallback_" + ("weak_sideband" if e["decision"] == "invalid" else "t_width")
                return e | {"n": n, "reason": reason, "sigma_pred": s_hat}
        return e | {"n": LOOKS[-1], "decision": "invalid", "reason": "noise_model_violated", "sigma_pred": s_hat}
    return {
        "estimate_rad": float(x.mean()),
        "half_width_rad": float(q * s_hat / np.sqrt(plan)),
        "visibility": v,
        "decision": "accept",
        "n": plan,
        "reason": "physics_planned",
        "sigma_pred": s_hat,
    }


def evaluate(recs: list[dict], policies: dict) -> tuple[dict, list[dict]]:
    """The organisers' summary metrics for each policy over a list of scene records."""
    summary, rows = {}, []
    for name, policy in policies.items():
        scored = []
        for i, rec in enumerate(recs):
            d = policy(rec)
            error = abs(d["estimate_rad"] - rec["truth"])
            low, high = d["estimate_rad"] - d["half_width_rad"], d["estimate_rad"] + d["half_width_rad"]
            scored.append(
                {
                    "scene": i,
                    "policy": name,
                    "n_pairs": int(d["n"]),
                    "total_frames": 2 * int(d["n"]),
                    "decision": d["decision"],
                    "reason": d.get("reason"),
                    "estimate_rad": d["estimate_rad"],
                    "half_width_rad": d["half_width_rad"],
                    "truth_rad": rec["truth"],
                    "measurement_error_rad": error,
                    "interval_covers_truth": bool(low <= rec["truth"] <= high),
                    "wrong_accept": bool(d["decision"] == "accept" and error > TOLERANCE_RAD),
                    "counts": rec.get("counts_true"),
                    "visibility_true": rec.get("vis_true"),
                    "sigma_pred": d.get("sigma_pred"),
                }
            )
        rows += scored
        accepted = [r for r in scored if r["decision"] == "accept"]
        rejected = [r for r in scored if r["decision"] != "accept"]
        summary[name] = {
            "accepted_coverage": len(accepted) / len(scored),
            "mean_total_frames": float(np.mean([r["total_frames"] for r in scored])),
            "accepted_measurement_mae_rad": float(np.mean([r["measurement_error_rad"] for r in accepted]))
            if accepted
            else None,
            "interval_coverage_all": float(np.mean([r["interval_covers_truth"] for r in scored])),
            "wrong_accept_fraction_all": sum(r["wrong_accept"] for r in scored) / len(scored),
            "wrong_accept_fraction_accepted": sum(r["wrong_accept"] for r in accepted) / len(accepted)
            if accepted
            else None,
            "n_accepted": len(accepted),
            "n_wrong": int(sum(r["wrong_accept"] for r in scored)),
            "frames_on_rejected": float(np.mean([r["total_frames"] for r in rejected])) if rejected else None,
        }
    return summary, rows


def split_records(split: str) -> list[dict]:
    """The organisers' six validation or test scenes, with the seeds and settings of their demo."""
    _, synthetic = starter()
    recs = []
    for i, (counts, visibility) in enumerate(SCENES):
        objects, references, truth = synthetic.simulate(SPLIT_START[split] + i, counts=counts, visibility=visibility)
        rec = record(objects, references, truth, keep_maps=True)
        rec.update(counts_true=counts, vis_true=visibility, seed=SPLIT_START[split] + i)
        recs.append(rec)
    return recs


def map_metrics(rec: dict, n: int) -> dict:
    """The organisers' map metrics (phase RMSE, gradient RMSE) at the stopping look."""
    core, _ = starter()
    metrics = core.metrics(rec["maps"][n], rec["truth_map"])
    return {k: metrics[k] for k in ("phase_rmse_rad", "gradient_rmse_rad_per_pixel")}


def polynomial_residual(phase, degree: int = 3, border: int = 64):
    """Phase map minus a low-order polynomial over the interior: in vacuum this leaves almost only noise."""
    h, _ = phase.shape
    y, x = np.mgrid[0 : phase.shape[0], 0 : phase.shape[1]] / h
    terms = [x**i * y**j for i in range(degree + 1) for j in range(degree + 1 - i)]
    design = np.stack(terms, -1)[border:-border, border:-border].reshape(-1, len(terms))
    z = phase[border:-border, border:-border].ravel()
    coefficients, *_ = np.linalg.lstsq(design, z, rcond=None)
    return z - design @ coefficients


def vacuum_noise_check(radius: int = 12) -> tuple[list[dict], dict]:
    """The shot-noise law on real K2 vacuum holograms (38 object/reference pairs, 4 groups of doses).

    1. Per-pixel phase noise against the prediction 2 ||h|| / (V sqrt(c)): the ratio is the detector constant, and its
       constancy over dose tests the 1 / sqrt(dose) law.
    2. The constant from the other pairs of the same group predicts the spread of the held-out pair's rectangle
       measurement. In vacuum the truth is 0, so z = m / (ratio sigma_pred) should be N(0, 1).
    """
    from PIL import Image

    core, _ = starter()
    from holo_challenge.public import dominant_carrier

    manifest = json.loads((VACUUM / "manifest.json").read_text())
    rows = []
    for pair in manifest["pairs"]:
        a = np.asarray(Image.open(VACUUM / pair["object"]), dtype=float)
        b = np.asarray(Image.open(VACUUM / pair["reference"]), dtype=float)
        carrier, _ = dominant_carrier(b)
        result = core.reconstruct(a, b, carrier=carrier, radius=radius)
        c = 0.5 * (a.mean() + b.mean())
        h = aperture(a.shape, radius)
        rows.append(
            {
                "group": pair["group"],
                "mode": pair["group"].split("-")[0],
                "exposure": float(pair["exposure_label"]),
                "visibility": float(result.visibility),
                "mean_value": float(c),
                "pix_sd": float(polynomial_residual(result.phase).std()),
                "pix_sd_pred": float(2 * np.sqrt(np.sum(h**2) / h.size) / (result.visibility * np.sqrt(c))),
                "m": float(core.measurement(result.phase)),
                "m_sd_pred": float(kappa(a.shape, radius) / (result.visibility * np.sqrt(c))),
            }
        )
    for row in rows:
        row["ratio"] = row["pix_sd"] / row["pix_sd_pred"]
    for row in rows:
        others = [o["ratio"] for o in rows if o["group"] == row["group"] and o is not row]
        row["ratio_loo"] = float(np.median(others))
        row["z"] = row["m"] / (row["ratio_loo"] * row["m_sd_pred"])
    summary = {}
    for mode in sorted({r["mode"] for r in rows}):
        group = [r for r in rows if r["mode"] == mode]
        dose = np.log([r["mean_value"] * r["visibility"] ** 2 for r in group])
        z = np.array([r["z"] for r in group])
        summary[mode] = {
            "n_pairs": len(group),
            "ratio_median": float(np.median([r["ratio"] for r in group])),
            "ratio_min": float(min(r["ratio"] for r in group)),
            "ratio_max": float(max(r["ratio"] for r in group)),
            "dose_slope": float(np.polyfit(dose, np.log([r["pix_sd"] for r in group]), 1)[0]),
            "z_sd": float(z.std(ddof=1)),
            "z_within_1p96": float(np.mean(np.abs(z) <= Z_95)),
            "z_sd_uncalibrated": float(np.std([r["m"] / r["m_sd_pred"] for r in group], ddof=1)),
        }
    return rows, summary


def main() -> None:
    calibration = calibrate(scene_set(300, CALIBRATION_START))
    q = calibration["q"]
    policies = {
        kind: (lambda r, kind=kind: policy_baseline(r, kind)) for kind in ("always_4", "always_16", "quality_gate")
    }
    policies["ours_physics_prior"] = lambda r: policy_physics_prior(r, q)
    policies["ours_physics_plugin"] = lambda r: policy_physics_plugin(r, q)
    out = {"calibration": calibration, "splits": {}, "stress": {}}
    rows = []
    for split in ("validation", "test"):
        recs = split_records(split)
        summary, scored = evaluate(recs, policies)
        for r in scored:
            r.update(map_metrics(recs[r["scene"]], r["n_pairs"]), set=split)
        out["splits"][split], rows = summary, rows + scored
    sets = {"clean": scene_set(300, STRESS_START)}
    for drift in DRIFTS_RAD:
        sets[f"drift_{drift}"] = scene_set(300, STRESS_START + int(drift * 1e7), drift_sd=drift)
    for name, recs in sets.items():
        summary, scored = evaluate(recs, policies)
        out["stress"][name], rows = summary, rows + [r | {"set": name} for r in scored]
    if (VACUUM / "manifest.json").exists():
        pairs, summary = vacuum_noise_check()
        out["vacuum"] = {"summary": summary, "pairs": pairs}
    pd.DataFrame(rows).to_csv(RESULTS / "transfer_3_20_scenes.csv.gz", index=False)
    (RESULTS / "transfer_3_20.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"q {q:.3f}, realised / predicted SD median {calibration['sd_ratio_median']:.2f}")
    for block in ("splits", "stress"):
        for name, summary in out[block].items():
            line = "  ".join(
                f"{k} {v['n_accepted']}/{v['mean_total_frames']:.1f}/{v['n_wrong']}" for k, v in summary.items()
            )
            print(f"{name:12s} accepted/frames/wrong  {line}")


if __name__ == "__main__":
    main()
