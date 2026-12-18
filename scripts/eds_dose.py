"""How many counts the element-map audit needs, and whether the wire's tantalum verdict holds at lower dose.

Protocol (fixed before the first run, Dec 17, 2026):
- The audit works on the summed spectrum of each spectrum image. That sum is binomially thinned to 1, 3, 10 and 30%
  of its counts, 10 seeds per dose, with the live time scaled alike: a shorter acquisition at the same count rate.
  The recorded spectrum is the 100% point.
- The audit of scripts/run_eds_audit.py runs unchanged on each thinned spectrum, for all three samples.
- On the wire, the filament spectrum of scripts/run_ta_escape.py is thinned the same way, and the free Ta M fit, the
  Ta L fit and the fit with the Sn L escape fixed at the Reed-Ware fraction are repeated. The line shape stays the one
  fitted on the full field, so only counting statistics change.
- Metrics: per element and dose, the share of seeds that keep the full-dose verdict and the verdicts seen; for Ta, the
  free-fit Ta M / Sn L ratio, the Ta M counts at the predicted escape and the Ta L counts, each in standard errors.
- The certified-spectra half of the plan is not run.
- No gate: the result states below which dose the audit's verdicts stop being stable.

Writes results/eds_dose.json. Needs the challenge package in data/challenge and the supplementary wire EDS data
(CLEAR_SUPPLEMENT, default data/challenge_supplement). About five minutes with eight processes.
"""

from __future__ import annotations

import json
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from run_ta_escape import FIELD, FILAMENT_WINDOW_KEV, OTHERS, families, regions, ta_with_fixed_escape

from clear_microscopy import eds
from clear_microscopy.data import RESULTS, SAMPLES

DOSES = (0.01, 0.03, 0.1, 0.3, 1.0)
SEEDS = range(10)


def thin(spectrum, dose: float, rng):
    """Binomial thinning: each recorded count is kept with probability ``dose``."""
    counts = np.rint(spectrum).astype(np.int64)
    return counts.astype(float) if dose >= 1 else rng.binomial(counts, dose).astype(float)


def audit_job(args: tuple) -> list[dict]:
    """Audit one thinned copy of a sample's summed spectrum."""
    warnings.filterwarnings("ignore")
    sample, dose, seed, (spectrum, energy_kev, claimed, matrix, live_time_s) = args
    spectrum = thin(spectrum, dose, np.random.default_rng([seed, int(dose * 1000)]))
    live = live_time_s * dose if live_time_s else None
    rows, _ = eds.audit_maps(spectrum[None, None, :], energy_kev, claimed, matrix, live)
    total = float(spectrum.sum())
    return [
        {
            "sample": sample,
            "dose": dose,
            "seed": seed,
            "counts": total,
            "element": r["element"],
            "verdict": r["verdict"],
        }
        for r in rows
    ]


def tantalum_input():
    """Energy axis, summed filament spectrum and full-field line shape of the wire's 440 um spectrum image."""
    field = eds.SUPPLEMENT / FIELD
    cube = np.load(field / "spectra.npz", allow_pickle=False)["spectra"].astype(np.float32)
    energy_ev = np.load(field / "energy_nominal_eV.npy", allow_pickle=False).astype(float)
    theta = eds.fit_window(
        energy_ev, cube.sum((0, 1)), families("Si", "Ta_M", *OTHERS), FILAMENT_WINDOW_KEV, n_background=4
    )["theta"]
    return energy_ev, cube[regions(cube, energy_ev)["filaments"]].sum(0), theta


def tantalum_job(args: tuple) -> dict:
    """Repeat the tantalum fits on one thinned copy of the filament spectrum."""
    warnings.filterwarnings("ignore")
    dose, seed, (energy_ev, filaments, theta) = args
    filaments = thin(filaments, dose, np.random.default_rng([seed, 7]))
    free = eds.fit_window(
        energy_ev, filaments, families("Si", "Ta_M", *OTHERS), FILAMENT_WINDOW_KEV, n_background=4, shape=theta
    )
    sn_l = eds.fit_window(energy_ev, filaments, families("Sn_L", "Ti_K"), (2.9, 4.8))["amp"]["Sn_L"]
    ta_l = eds.fit_window(energy_ev, filaments, families("Cu_K", "Ta_L"), (7.4, 10.4))
    fixed = ta_with_fixed_escape(energy_ev, filaments, sn_l, float(eds.si_escape_fraction(3.444)), theta)
    return {
        "dose": dose,
        "seed": seed,
        "filament_counts": float(filaments.sum()),
        "ta_m_over_sn_l": free["amp"]["Ta_M"] / max(sn_l, 1.0),
        "ta_m_free_z": free["amp"]["Ta_M"] / free["se"]["Ta_M"],
        "ta_m_at_predicted_escape_z": fixed["ta_m_counts"] / fixed["ta_m_se"],
        "ta_l_z": ta_l["amp"]["Ta_L"] / ta_l["se"]["Ta_L"],
    }


def summarise(audit: pd.DataFrame, ta: pd.DataFrame) -> dict:
    full = audit[audit.dose == 1.0].set_index(["sample", "element"]).verdict
    keys = zip(audit["sample"], audit.element, audit.verdict, strict=True)
    audit = audit.assign(kept=[full[(s, e)] == v for s, e, v in keys])
    stability = []
    for (sample, element, dose), g in audit[audit.dose < 1].groupby(["sample", "element", "dose"]):
        stability.append(
            {
                "sample": sample,
                "element": element,
                "dose": dose,
                "full_dose_verdict": full[(sample, element)],
                "kept": float(g.kept.mean()),
                "verdicts": g.verdict.value_counts().to_dict(),
                "median_counts": float(g.counts.median()),
            }
        )
    tantalum = ta.groupby("dose").agg(["median", "min", "max"]).drop(columns="seed")
    tantalum.columns = [f"{a}_{b}" for a, b in tantalum.columns]
    return {"stability": stability, "tantalum": tantalum.reset_index().to_dict("records")}


def main() -> None:
    spectra = {}
    for sample in SAMPLES:
        cube, energy_kev, claimed, matrix, live_time_s, _ = eds.load_audit_sample(sample)
        spectra[sample] = (cube.reshape(-1, cube.shape[2]).sum(0), energy_kev, claimed, matrix, live_time_s)
    ta_input = tantalum_input()
    runs = [(1.0, 0)] + [(d, k) for d in DOSES[:-1] for k in SEEDS]
    audit_jobs = [(s, d, k, spectra[s]) for s in SAMPLES for d, k in runs]
    ta_jobs = [(d, k, ta_input) for d, k in runs]
    with Pool(8) as pool:
        audit = pd.DataFrame([row for rows in pool.map(audit_job, audit_jobs, chunksize=1) for row in rows])
        ta = pd.DataFrame(pool.map(tantalum_job, ta_jobs, chunksize=1))
    summary = summarise(audit, ta)
    out = {"protocol": __doc__.split("Protocol")[1].split("Writes")[0].strip(), **summary}
    (RESULTS / "eds_dose.json").write_text(json.dumps(out, indent=1, default=float))
    stability = pd.DataFrame(summary["stability"])
    print(stability.pivot(index=["sample", "element", "full_dose_verdict"], columns="dose", values="kept").round(2))
    print(pd.DataFrame(summary["tantalum"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
