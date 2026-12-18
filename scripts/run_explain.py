"""Explain the contrast of every electron-image channel, score segmentations and measure signal support.

Writes results/contrast.json, results/contrast_features.csv, results/segmentation.json and
results/signal_support.json. Needs the challenge package in data/challenge. About two minutes.
"""

import argparse
import json

import pandas as pd

from clear_microscopy import contrast, stacks
from clear_microscopy.data import RESULTS, SAMPLES

FEATURE_COLUMNS = [
    "sample",
    "channel",
    "id",
    "polarity",
    "area_um2",
    "peak_z",
    "x_um",
    "y_um",
    "evidence_cover",
    "label",
    "p_label",
    "p_composition",
    "p_relief",
    "p_both",
    "p_unexplained",
    "contrast_sd",
    "composition_share",
    "relief_share",
    "explained",
]


def explain_sample(stack, n_draws, seed):
    summaries, tables = [], []
    for channel in stack.electron:
        result = contrast.explain(stack, channel, n_draws=n_draws, seed=seed)
        features = result["features"].assign(sample=stack.sample, channel=channel)
        explained = features[features.label != "missing evidence"]
        salience = explained.peak_z * explained.area_um2**0.5
        top = explained.loc[salience.nlargest(5).index]
        summaries.append(
            {
                "sample": stack.sample,
                "channel": channel,
                "n_features": int(len(features)),
                "n_explained": int(len(explained)),
                "label_counts": {k: int(v) for k, v in features.label.value_counts().items()},
                "mean_p_label": float(explained.p_label.mean()) if len(explained) else None,
                "cv_r2": result["cv_r2"],
                "evidence_weights": result["evidence_weights"],
                "top_features": top[
                    [
                        "id",
                        "polarity",
                        "area_um2",
                        "x_um",
                        "y_um",
                        "label",
                        "p_label",
                        "composition_share",
                        "relief_share",
                    ]
                ].to_dict("records"),
            }
        )
        tables.append(features.reindex(columns=FEATURE_COLUMNS))
        print(f"{stack.sample:8s} {channel:12s} features {len(features):4d}  cv R2 {result['cv_r2']:.2f}")
    return summaries, tables


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--draws", type=int, default=24, help="registration and bootstrap draws per feature label")
    parser.add_argument("--segmentation-draws", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    summaries, tables, segmentation, support = [], [], [], []
    for sample in SAMPLES:
        stack = stacks.build(sample)
        s, t = explain_sample(stack, args.draws, args.seed)
        summaries += s
        tables += t
        segmentation += contrast.segmentation_scorecard(sample, n_draws=args.segmentation_draws, seed=args.seed)
        support += contrast.signal_support(stack)
    support += contrast.wire_overview_support()

    meta = {"common_sigma_um": contrast.COMMON_SIGMA_UM, "draws": args.draws, "seed": args.seed}
    (RESULTS / "contrast.json").write_text(json.dumps({**meta, "channels": summaries}, indent=1, default=float))
    pd.concat(tables).to_csv(RESULTS / "contrast_features.csv", index=False, float_format="%.4g")
    (RESULTS / "segmentation.json").write_text(json.dumps(segmentation, indent=1, default=float))
    (RESULTS / "signal_support.json").write_text(json.dumps(support, indent=1, default=float))
    print("wrote contrast.json, contrast_features.csv, segmentation.json, signal_support.json")


if __name__ == "__main__":
    main()
