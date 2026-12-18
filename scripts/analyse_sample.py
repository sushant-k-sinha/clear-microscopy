"""Analyse any sample from a description file: every step its channels allow, with reasons for the rest.

Usage: python scripts/analyse_sample.py samples/<name>.json [more descriptions]

Writes results/samples/<name>/summary.json, features.csv and preview.npz. The description format is documented in
``clear_microscopy.samples``; ``samples/brass.json`` describes the brass sample this way and reproduces the built-in
brass results.
"""

import argparse
import json
import warnings

import numpy as np

from clear_microscopy import sample_analysis, samples
from clear_microscopy.data import RESULTS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("descriptions", nargs="+", help="sample description files (JSON)")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    for path in args.descriptions:
        desc = samples.load_description(path)
        if not desc["root"].exists():
            print(f"{desc['name']}: data folder {desc['root']} not found; skipped")
            continue
        summary, features, preview = sample_analysis.analyse(desc)
        out = RESULTS / "samples" / desc["name"]
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
        features.to_csv(out / "features.csv", index=False, float_format="%.4g")
        np.savez_compressed(out / "preview.npz", **preview)
        done = [k for k in ("explain", "height", "recommend") if k in summary]
        registered = len(summary["registrations"])
        print(f"{desc['name']}: registered {registered} channels; ran {done}; skipped {summary['skipped']}")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
