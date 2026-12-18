"""Cause labels under realistic degradation: noise, misregistration, EDS blur and correlated causes.

Protocol (fixed before the first run, Dec 17, 2026):
- Scenes and scoring as in benchmarks/contrast_synthetic.py (composition-only discs, relief-only bumps and pits, raised
  composition steps; truth from re-simulating each channel with one cause at a time; SE and BSD sum channels; the
  same three single-channel rules as baselines; 12 registration draws per feature label).
- One factor varied at a time from the default scene, 10 seeds per setting:
  - detector noise x0.5, x1 (default), x2, x4;
  - misregistration of the cause maps (EDS and AFM shifted together) by 1 and 3 pixels (0.05 and 0.15 um);
  - extra EDS blur of 0.4 and 0.8 um (Gaussian sigma) on top of the default 0.4 um;
  - correlated causes: 2 composition-only, 2 relief-only and 14 combined features (default 6, 6, 6).
- Added after the first run (diagnostic, not part of the registered comparison): the two EDS-blur settings rerun
  with the cause model's common resolution set to the EDS resolution (sigma 0.57 and 0.89 um instead of 0.25 um);
  truth labels stay at the default resolution. Also added after the first run: each method's errors split into a
  wrong cause and an abstention (the label "unexplained"); the single-channel rules never abstain.
- Metrics: label accuracy per setting (mean and s.d. over seeds) for the cause model and each rule; accuracy of the
  "both" label; expected calibration error of the label probability.

Writes results/contrast_stress.json. About five minutes with eight processes.
"""

from __future__ import annotations

import json
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from contrast_synthetic import RULE_THRESHOLD_SD, calibration, feature_contrast_sd
from scipy import ndimage

from clear_microscopy import contrast
from clear_microscopy.data import RESULTS

SEEDS = range(10)
DRAWS = 12
SETTINGS = {
    "default": {},
    "noise x0.5": {"noise": 0.5},
    "noise x2": {"noise": 2.0},
    "noise x4": {"noise": 4.0},
    "misregistered 1 px": {"shift_px": 1},
    "misregistered 3 px": {"shift_px": 3},
    "EDS blur +0.4 um": {"eds_blur_um": 0.4},
    "EDS blur +0.8 um": {"eds_blur_um": 0.8},
    "EDS blur +0.4 um, matched": {"eds_blur_um": 0.4, "match": True},
    "EDS blur +0.8 um, matched": {"eds_blur_um": 0.8, "match": True},
    "correlated causes": {"mix": (2, 2, 14)},
}
EDS_SIGMA_UM = 0.4  # EDS blur of the default synthetic scene
METHODS = ("cause_model", "bsd_only", "se_only", "eds_only")


def scene(seed: int, noise=1.0, shift_px=0, eds_blur_um=0.0, mix=(6, 6, 6), match=False):
    """The default synthetic scene with one degradation applied, and the resolution the cause model should use."""
    sigma_um = float(np.hypot(EDS_SIGMA_UM, eds_blur_um)) if match else contrast.COMMON_SIGMA_UM
    stack, oracle = contrast.synthetic_scene(seed=seed, noise=0.03 * noise, mix=mix)
    if eds_blur_um:
        stack.material["EDS Z"] = ndimage.gaussian_filter(stack.material["EDS Z"], eds_blur_um / stack.pixel_um)
    if shift_px:
        stack.material["EDS Z"] = np.roll(stack.material["EDS Z"], (shift_px, shift_px), axis=(0, 1))
        stack.height_um = np.roll(stack.height_um, (shift_px, shift_px), axis=(0, 1))
    return stack, oracle, sigma_um


def job(args: tuple) -> list[dict]:
    warnings.filterwarnings("ignore")
    name, seed = args
    stack, oracle, sigma_um = scene(seed, **SETTINGS[name])
    rows = []
    for channel in ("SE", "BSD sum"):
        result = contrast.explain(stack, channel, n_draws=DRAWS, seed=seed, sigma_um=sigma_um)
        truth = contrast.oracle_labels(result, oracle[channel], stack.pixel_um)
        rings = contrast.feature_rings(result["labels"], stack.pixel_um)
        bsd = feature_contrast_sd(stack.electron["BSD sum"], rings, stack.pixel_um)
        eds = feature_contrast_sd(stack.material["EDS Z"], rings, stack.pixel_um)
        for r in truth.itertuples():
            rows.append(
                {
                    "setting": name,
                    "seed": seed,
                    "channel": channel,
                    "truth": r.truth,
                    "cause_model": r.label,
                    "p_label": r.p_label,
                    "bsd_only": "composition" if abs(bsd[r.id]) > RULE_THRESHOLD_SD else "relief",
                    "se_only": "relief",
                    "eds_only": "composition" if abs(eds[r.id]) > RULE_THRESHOLD_SD else "relief",
                }
            )
    return rows


def summarise(df: pd.DataFrame) -> list[dict]:
    out = []
    for name, group in df.groupby("setting", sort=False):
        per_seed = group.groupby("seed").apply(lambda g: pd.Series({m: (g[m] == g.truth).mean() for m in METHODS}))
        both = group[group.truth == "both"]
        _, ece = calibration(group.p_label.to_numpy(float), (group.cause_model == group.truth).to_numpy(float))
        out.append(
            {
                "setting": name,
                "features": len(group),
                **{f"{m}_mean": float(per_seed[m].mean()) for m in METHODS},
                **{f"{m}_sd": float(per_seed[m].std(ddof=1)) for m in METHODS},
                **{
                    f"{m}_wrong_cause": float(((group[m] != group.truth) & (group[m] != "unexplained")).mean())
                    for m in METHODS
                },
                "cause_model_unexplained": float((group.cause_model == "unexplained").mean()),
                "both_label_accuracy": float((both.cause_model == "both").mean()) if len(both) else float("nan"),
                "both_features": len(both),
                "expected_calibration_error": ece,
            }
        )
    return out


def main() -> None:
    jobs = [(name, seed) for name in SETTINGS for seed in SEEDS]
    with Pool(8) as pool:
        df = pd.DataFrame([row for rows in pool.map(job, jobs, chunksize=1) for row in rows])
    summary = summarise(df)
    out = {"protocol": __doc__.split("Protocol")[1].split("Writes")[0].strip(), "summary": summary}
    (RESULTS / "contrast_stress.json").write_text(json.dumps(out, indent=1, default=float))
    columns = [
        "setting",
        "cause_model_mean",
        "cause_model_wrong_cause",
        "cause_model_unexplained",
        "eds_only_mean",
        "eds_only_wrong_cause",
        "bsd_only_mean",
        "bsd_only_wrong_cause",
    ]
    print(pd.DataFrame(summary)[columns].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
