"""How much the contrast labels depend on the registration: every registered offset moved by a multiple of its s.d.

Protocol (fixed before the first run, Dec 17, 2026):
- Each sample's stack is rebuilt with every evidence-to-image offset shifted by k times its posterior s.d. (per axis)
  in a random direction: k = 1, 3 and 10, five directions each. The electron-to-electron control pairs are not
  shifted. The shift moves the registration posterior as a whole, so the draws inside the explanation are centred on
  the shifted offset. k = 0 reruns the shipped configuration and must reproduce the shipped labels.
- Once more with the package's own coordinates; the registration draws are then switched off, because they are
  centred on our offsets, and only the block bootstrap remains.
- Every electron channel is explained with the settings of scripts/run_explain.py (24 draws, seed 0).
- Metrics against the shipped results: Cohen's kappa over features labelled in both runs, the share of those whose
  label changed, and the share of shipped labelled features that lost their evidence; the change in the material and
  relief evidence weights (Shapley R^2); the segmentation AUCs of contrast.segment_scores.
- Added after the first run: for every shifted run, whether each feature's label changed, against the probability the
  shipped run gave its label (does the reported confidence anticipate which labels move?).
- No gate: the script measures how much of the Task 1 answer rests on the alignment.

Writes results/explain_sensitivity.json. Needs the challenge package in data/challenge. About ten minutes with six
processes.
"""

from __future__ import annotations

import dataclasses
import json
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

from clear_microscopy import align, contrast, stacks, stats
from clear_microscopy.data import RESULTS, SAMPLES

MULTIPLES = (0, 1, 3, 10)
DIRECTIONS = 5
DRAWS, SEED = 24, 0
_load_offsets = align.load_offsets


def shifted_offsets(k: float, rng):
    """A replacement for align.load_offsets that moves every evidence pair by k s.d. in a random direction."""

    def load(sample: str, path=None) -> dict:
        table = _load_offsets(sample, path)
        out = {}
        for name, entry in table.items():
            entry = json.loads(json.dumps(entry))
            if "(control)" not in name and k:
                angle = rng.uniform(0, 2 * np.pi)
                d = k * np.asarray(entry["sigma_um"], float) * (np.cos(angle), np.sin(angle))
                entry["offset_um"] = list(np.asarray(entry["offset_um"], float) + d)
                entry["transform"]["shift_um"] = list(np.asarray(entry["transform"]["shift_um"], float) + d)
                if entry.get("similarity"):
                    entry["similarity"]["t_um"] = list(np.asarray(entry["similarity"]["t_um"], float) + d)
            out[name] = entry
        return out

    return load


def job(args: tuple) -> dict:
    """Explain every channel of one sample under one registration condition."""
    warnings.filterwarnings("ignore")
    sample, condition, k, direction = args
    align.load_offsets = shifted_offsets(k, np.random.default_rng([SAMPLES.index(sample), k, direction]))
    if condition == "package coordinates":
        stack = dataclasses.replace(stacks.build(sample, registered=False), redraw=None)
    else:
        stack = stacks.build(sample)
    channels = {}
    for channel in stack.electron:
        result = contrast.explain(stack, channel, n_draws=DRAWS, seed=SEED)
        channels[channel] = {
            "labels": dict(zip(result["features"].id.astype(int), result["features"].label, strict=True)),
            "weights": result["evidence_weights"],
        }
    auc = {task: m["auc"] for task, m in contrast.segment_scores(stack).items() if "auc" in m}
    return {"sample": sample, "condition": condition, "k": k, "direction": direction, "channels": channels, "auc": auc}


def compare(run: dict, shipped: pd.DataFrame, weights: dict, auc: dict) -> list[dict]:
    """Rows of agreement between one run and the shipped results, one per channel."""
    rows = []
    for channel, out in run["channels"].items():
        ref = shipped[(shipped["sample"] == run["sample"]) & (shipped.channel == channel)].set_index("id").label
        new = pd.Series(out["labels"]).reindex(ref.index)
        labelled = ref != "missing evidence"
        both = labelled & (new != "missing evidence")
        w0, w1 = weights[(run["sample"], channel)], out["weights"]
        rows.append(
            {
                **{key: run[key] for key in ("sample", "condition", "k", "direction")},
                "channel": channel,
                "n_compared": int(both.sum()),
                "kappa": stats.cohen_kappa(ref[both], new[both]),
                "changed": float(np.mean(ref[both] != new[both])) if both.any() else float("nan"),
                "lost_evidence": float(np.mean(new[labelled] == "missing evidence"))
                if labelled.any()
                else float("nan"),
                "material_weight_change": w1["material"] - w0["material"],
                "relief_weight_change": (w1["relief: slope"] + w1["relief: shape"])
                - (w0["relief: slope"] + w0["relief: shape"]),
                **{f"auc: {task}": value - auc[(run["sample"], task)] for task, value in run["auc"].items()},
            }
        )
    return rows


def feature_flips(run: dict, shipped: pd.DataFrame) -> list[dict]:
    """One record per feature labelled in both runs: the shipped label's probability and whether the label changed."""
    out = []
    for channel, labels in run["channels"].items():
        ref = shipped[(shipped["sample"] == run["sample"]) & (shipped.channel == channel)].set_index("id")
        for i, row in ref[ref.label != "missing evidence"].iterrows():
            new = labels["labels"].get(int(i), "missing evidence")
            if new != "missing evidence":
                out.append({"condition": run["condition"], "p_label": row.p_label, "changed": new != row.label})
    return out


def main() -> None:
    jobs = [(s, "registered", 0, 0) for s in SAMPLES] + [(s, "package coordinates", 0, 0) for s in SAMPLES]
    jobs += [(s, f"{k} s.d.", k, d) for s in SAMPLES for k in MULTIPLES[1:] for d in range(DIRECTIONS)]
    with Pool(6, maxtasksperchild=1) as pool:
        runs = pool.map(job, jobs, chunksize=1)
    shipped = pd.read_csv(RESULTS / "contrast_features.csv")
    channels = json.loads((RESULTS / "contrast.json").read_text())["channels"]
    weights = {(c["sample"], c["channel"]): c["evidence_weights"] for c in channels}
    seg = json.loads((RESULTS / "segmentation.json").read_text())
    auc = {(r["sample"], r["task"]): r["registered"] for r in seg if r["metric"] == "auc"}
    rows = pd.DataFrame([row for run in runs for row in compare(run, shipped, weights, auc)])
    summary = (
        rows.groupby(["condition", "sample", "channel"], sort=False)
        .agg(
            kappa=("kappa", "mean"),
            kappa_min=("kappa", "min"),
            changed=("changed", "mean"),
            lost_evidence=("lost_evidence", "mean"),
            material_weight_change=("material_weight_change", "mean"),
            n_compared=("n_compared", "mean"),
        )
        .reset_index()
    )
    flips = pd.DataFrame([f for run in runs if run["k"] for f in feature_flips(run, shipped)])
    confidence = pd.cut(flips.p_label, [0, 0.6, 0.8, 0.95, 1.0], labels=["< 0.6", "0.6–0.8", "0.8–0.95", ">= 0.95"])
    by_confidence = (
        flips.groupby(["condition", confidence], sort=False, observed=True)
        .changed.agg(changed="mean", features="size")
        .reset_index()
        .rename(columns={"p_label": "shipped_p_label"})
    )
    out = {
        "protocol": __doc__.split("Protocol")[1].split("Writes")[0].strip(),
        "runs": rows.to_dict("records"),
        "summary": summary.to_dict("records"),
        "changed_by_confidence": by_confidence.to_dict("records"),
    }
    (RESULTS / "explain_sensitivity.json").write_text(json.dumps(out, indent=1, default=float))
    print(summary.round(3).to_string(index=False))
    print(by_confidence.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
