"""Does the planner's advantage hold beyond three hand-picked requests? Every feature request the samples allow.

Protocol (fixed before the first run, Dec 17, 2026):
- Requests: every combination of sample, material (the three options each sample allows, "any" included), property
  (height above surroundings, depth below surroundings, relief magnitude), size (any; at most or at least the median
  area of the sample's features with AFM truth) and goal (top 3, 5 or 10), compiled by queries.compile_query. A
  request is kept if it has at least max(12, 3k) qualifying features with AFM truth; the rest cannot be scored.
- Replays: 20 random starts per request (planner.replay; one start per seed shared by all policies except raster).
  Policies: ours, random, raster, rank by the obvious proxy, spatial GP, and the best single channel in hindsight
  (which uses the truth to choose the channel, an upper bound for any single-channel rule).
- Metrics per request: median AFM minutes to measure the whole top k; when ours stops, the share of runs that stopped,
  recall and value. Across requests: the share where ours is faster than each baseline, with an exact two-sided sign
  test (ties dropped), and the median minutes saved.
- Added after the first run: the same comparison split by property, because the obvious proxy (each feature's
  signed BSD height contrast) suits height and depth requests but not relief magnitude.
- No gate.

Writes results/request_suite.json. Needs the challenge package in data/challenge. About ten minutes with eight
processes.
"""

from __future__ import annotations

import itertools
import json
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from clear_microscopy import planner, queries
from clear_microscopy.data import RESULTS

SAMPLES = ("brass", "polymer", "wire")
SEEDS = range(20)
KS = (3, 5, 10)
POLICIES = planner.POLICIES + ("greedy_oracle_proxy",)
BASELINES = [p for p in POLICIES if p != "ours"]


def median_area(sample: str) -> float:
    universe, _ = queries.compile_query(queries.FeatureQuery(sample=sample))
    return float(universe.candidates.area_um2.median())


def requests(areas: dict) -> list[dict]:
    out = []
    for sample in SAMPLES:
        sizes = {"any": (None, None), "small": (None, areas[sample]), "large": (areas[sample], None)}
        for material, prop, (size, (lo, hi)), k in itertools.product(
            queries.MATERIALS[sample], queries.PROPERTIES, sizes.items(), KS
        ):
            out.append(
                {"sample": sample, "material": material, "property": prop, "size": size, "k": k, "min": lo, "max": hi}
            )
    return out


def job(request: dict) -> dict:
    warnings.filterwarnings("ignore")
    query = queries.FeatureQuery(
        sample=request["sample"],
        material=request["material"],
        property=request["property"],
        min_area_um2=request["min"],
        max_area_um2=request["max"],
        k=request["k"],
    )
    universe, _ = queries.compile_query(query)
    n, k = len(universe.candidates), request["k"]
    out = {**{key: v for key, v in request.items() if key not in ("min", "max")}, "candidates": n}
    if n < max(12, 3 * k):
        return {**out, "scored": False}
    runs = planner.replay(universe, k=k, seeds=SEEDS, policies=POLICIES)
    summary = planner.summarize(universe, runs, k).set_index("policy")
    ours = runs[runs.policy == "ours"]
    return {
        **out,
        "scored": True,
        **{f"minutes_{p}": float(summary.loc[p, "minutes_to_all_top_k"]) for p in POLICIES},
        "ours_stopped": float(ours.stop_step.notna().mean()),
        "recall_when_ours_stops": float(summary.loc["ours", "recall_when_ours_stops"]),
        "value_when_ours_stops": float(summary.loc["ours", "value_when_ours_stops"]),
        "minutes_when_ours_stops": float(np.nanmedian(ours.stop_minutes)) if ours.stop_step.notna().any() else None,
    }


def compare(scored: pd.DataFrame) -> list[dict]:
    rows = []
    for baseline in BASELINES:
        saved = scored[f"minutes_{baseline}"] - scored.minutes_ours
        wins, losses = int((saved > 0).sum()), int((saved < 0).sum())
        rows.append(
            {
                "baseline": baseline,
                "requests": len(scored),
                "ours_faster": wins,
                "ours_slower": losses,
                "ties": int((saved == 0).sum()),
                "sign_test_p": float(binomtest(wins, wins + losses).pvalue) if wins + losses else None,
                "median_minutes_saved": float(saved.median()),
                "median_relative_saving": float((saved / scored[f"minutes_{baseline}"]).median()),
            }
        )
    return rows


def main() -> None:
    warnings.filterwarnings("ignore")
    areas = {s: median_area(s) for s in SAMPLES}
    with Pool(8) as pool:
        rows = pd.DataFrame(pool.map(job, requests(areas), chunksize=1))
    scored = rows[rows.scored].reset_index(drop=True)
    by_sample = {s: compare(g) for s, g in scored.groupby("sample")}
    out = {
        "protocol": __doc__.split("Protocol")[1].split("Writes")[0].strip(),
        "median_area_um2": areas,
        "requests_total": len(rows),
        "requests_scored": len(scored),
        "comparison": compare(scored),
        "comparison_by_sample": by_sample,
        "comparison_by_property": {p: compare(g) for p, g in scored.groupby("property")},
        "stopping": {
            "stopped": float(scored.ours_stopped.mean()),
            "recall_when_ours_stops_median": float(scored.recall_when_ours_stops.median()),
            "value_when_ours_stops_median": float(scored.value_when_ours_stops.median()),
        },
        "requests": rows.to_dict("records"),
    }
    (RESULTS / "request_suite.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"{len(scored)} of {len(rows)} requests scored")
    print(pd.DataFrame(out["comparison"]).round(3).to_string(index=False))
    print(out["stopping"])


if __name__ == "__main__":
    main()
