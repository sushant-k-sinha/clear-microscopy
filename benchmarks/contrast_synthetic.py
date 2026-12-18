"""Contrast labels on synthetic scenes with known causes -> results/contrast_synthetic.json.

Each scene holds composition-only discs, relief-only bumps and pits, and raised composition steps. The true label of a
feature in a channel comes from re-simulating that channel with composition only and with relief only. The cause model
is compared with three single-channel rules a microscopist might use, fixed in advance:

    BSD-only   a feature whose BSD-sum contrast exceeds 1 s.d. is composition, otherwise relief
    SE-only    SE contrast is relief
    EDS-only   a feature over an EDS step larger than 1 s.d. is composition, otherwise relief

Calibration: Brier score and expected calibration error (5 bins) of the label probability for "label is correct".
"""

import argparse
import json

import numpy as np
import pandas as pd

from clear_microscopy import contrast
from clear_microscopy.data import RESULTS

RULE_THRESHOLD_SD = 1.0


def feature_contrast_sd(image, rings, pixel_um):
    """Feature-minus-ring contrast of every feature, in units of the image's standard deviation."""
    smoothed = contrast.blur(image, pixel_um)
    smoothed = (smoothed - smoothed.mean()) / (smoothed.std() + 1e-12)
    flat = smoothed.ravel()
    return {i: float(flat[f].mean() - flat[r].mean()) for i, (f, r) in rings.items()}


def calibration(p, correct, bins=5):
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    ece = sum(
        abs(p[which == b].mean() - correct[which == b].mean()) * (which == b).mean()
        for b in range(bins)
        if (which == b).any()
    )
    return float(np.mean((p - correct) ** 2)), float(ece)


def run(seeds, n_draws):
    rows = []
    for seed in seeds:
        stack, oracle = contrast.synthetic_scene(seed=seed)
        for channel in ("SE", "BSD sum"):
            result = contrast.explain(stack, channel, n_draws=n_draws, seed=seed)
            truth = contrast.oracle_labels(result, oracle[channel], stack.pixel_um)
            rings = contrast.feature_rings(result["labels"], stack.pixel_um)
            bsd = feature_contrast_sd(stack.electron["BSD sum"], rings, stack.pixel_um)
            eds = feature_contrast_sd(stack.material["EDS Z"], rings, stack.pixel_um)
            for r in truth.itertuples():
                rows.append(
                    {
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
    return pd.DataFrame(rows)


def summarize(df):
    methods = ("cause_model", "bsd_only", "se_only", "eds_only")
    per_seed = df.groupby("seed").apply(lambda g: pd.Series({m: (g[m] == g.truth).mean() for m in methods}))
    correct = (df.cause_model == df.truth).to_numpy(float)
    brier, ece = calibration(df.p_label.to_numpy(float), correct)
    return {
        "seeds": sorted(int(s) for s in df.seed.unique()),
        "n_features": int(len(df)),
        "accuracy_mean": {m: float(per_seed[m].mean()) for m in methods},
        "accuracy_sd": {m: float(per_seed[m].std(ddof=1)) for m in methods},
        "accuracy_pooled": {m: float((df[m] == df.truth).mean()) for m in methods},
        "p_label_when_right": float(df.p_label[correct == 1].mean()),
        "p_label_when_wrong": float(df.p_label[correct == 0].mean()),
        "brier": brier,
        "expected_calibration_error": ece,
        "confusion_truth_to_label": pd.crosstab(df.truth, df.cause_model).to_dict(orient="index"),
        "rule_threshold_sd": RULE_THRESHOLD_SD,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--draws", type=int, default=12)
    args = parser.parse_args()
    df = run(range(args.seeds), args.draws)
    summary = summarize(df)
    (RESULTS / "contrast_synthetic.json").write_text(json.dumps(summary, indent=1))
    acc, sd = summary["accuracy_mean"], summary["accuracy_sd"]
    for m in acc:
        print(f"{m:12s} accuracy {acc[m]:.3f} +/- {sd[m]:.3f}")
    print(f"{summary['n_features']} features, {len(summary['seeds'])} seeds; Brier {summary['brier']:.3f}")


if __name__ == "__main__":
    main()
