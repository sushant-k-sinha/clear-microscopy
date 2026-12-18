"""Replay the measurement planner on the recorded data and write results/recommend.json.

Three replays: (1) instrument choice on the brass request (EDS spot or AFM tile; 5 survey doses x 10
seeds); (2) the higher-resolution scan (native, 0.45 um and 2 um surveys, with and without zooms; zoom time 5, 10 and
30 s; 3 doses x 10 seeds, paired over identical replays); (3) the planner on the three requests against baselines
(20 random starts). Also the ranked candidate table for the brass request mid-session. Runs in parallel, a few minutes.
"""

import argparse
import json
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from clear_microscopy import planner, queries
from clear_microscopy.data import RESULTS

DOSES = (0.01, 0.02, 0.05, 0.2, 1.0)
ZOOM_DOSES = (0.02, 0.05, 0.2)
ZOOM_TIMES_S = (5.0, 10.0, 30.0)
SURVEY_BINS = (8, 36)  # 0.45 um pixels (the EDS map's) and 2 um pixels (one per tile)
SEEDS = range(10)
REQUEST_SEEDS = range(20)
REQUEST_POLICIES = planner.POLICIES + ("greedy_oracle_proxy",)
STAT_KEYS = (
    "stop_minutes",
    "stop_hits",
    "stop_value_ratio",
    "stop_fp",
    "stop_n_afm",
    "stop_n_eds",
    "stop_n_zoom",
    "minutes_to_full_recall",
)


def _row(result, **labels):
    return {**labels, **{k: result.get(k, np.nan) for k in STAT_KEYS}}


def instrument_job(args):
    warnings.filterwarnings("ignore")
    dose, seed = args
    problem = queries.brass_survey_problem(dose, seed)
    q = problem.tiles.q_survey
    context = {
        "ambiguous_tiles": int(((q > 0.01) & (q < 0.99)).sum()),
        "survey_misclassified": int(((q > 0.5) != (problem.tiles.q_true > 0.5)).sum()),
    }
    return [
        _row(planner.run_instrument_policy(problem, policy), dose=dose, seed=seed, policy=policy, **context)
        for policy in planner.INSTRUMENT_POLICIES
    ]


def zoom_job(args):
    warnings.filterwarnings("ignore")
    dose, seed, zoom_s = args
    arms = [
        (f"survey {b}x coarser" + suffix, b, policy)
        for b in SURVEY_BINS
        for suffix, policy in (("", "voi"), (" + zoom", "voi_zoom"))
    ]
    # the zoom time only matters where zooms are possible, so the other arms run once, at the default time
    arms = [a for a in arms if zoom_s == queries.ZOOM_S or a[2] == "voi_zoom"]
    if zoom_s == queries.ZOOM_S:
        arms.insert(0, ("native survey", 1, "voi"))
    problems, rows = {}, []
    for arm, survey_bin, policy in arms:
        if survey_bin not in problems:
            problems[survey_bin] = queries.brass_survey_problem(dose, seed, survey_bin=survey_bin, zoom_s=zoom_s)
        rows.append(
            _row(
                planner.run_instrument_policy(problems[survey_bin], policy),
                arm=arm,
                dose=dose,
                seed=seed,
                zoom_s=zoom_s,
            )
        )
    return rows


def request_job(args):
    warnings.filterwarnings("ignore")
    sample, seed = args
    universe = queries.REQUESTS[sample]()
    runs = planner.replay(universe, k=5, seeds=[seed], policies=REQUEST_POLICIES)
    return runs.assign(sample=sample)


def paired(frame, arm_a, arm_b, column, n_boot=4000, seed=0):
    """Mean paired difference (b - a) over identical replays, bootstrap 95% interval, counts and Wilcoxon p."""
    key = ["dose", "seed"]
    a = frame[frame.arm == arm_a].set_index(key)[column]
    b = frame[frame.arm == arm_b].set_index(key)[column]
    d = (b - a).dropna()
    rng = np.random.default_rng(seed)
    boot = [rng.choice(d.values, len(d)).mean() for _ in range(n_boot)]
    nonzero = d[d != 0]
    return {
        "comparison": f"{arm_b} minus {arm_a}",
        "metric": column,
        "n": int(len(d)),
        "mean_difference": float(d.mean()),
        "ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
        "higher": int((d > 0).sum()),
        "lower": int((d < 0).sum()),
        "wilcoxon_p": float(wilcoxon(nonzero).pvalue) if len(nonzero) else None,
    }


def candidate_table(dose=0.02, seed=0, n_afm=6, n=10):
    """The ranked table for the brass request after the planner's first ``n_afm`` AFM tiles."""
    problem = queries.brass_survey_problem(dose, seed)
    session = planner.InstrumentPlanner(problem)
    while sum(1 for a, _, _ in session.log if a == "afm") < n_afm:
        action, i = session.next_action("voi")
        session.apply(action, i)
    table = session.candidate_table(n=n)
    return {
        "dose": dose,
        "seed": seed,
        "after_actions": session.log,
        "minutes_spent": session.minutes,
        "table": table.round(4).to_dict("records"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()
    with Pool(args.processes) as pool:
        instrument = pd.DataFrame(
            [r for rows in pool.map(instrument_job, [(d, s) for d in DOSES for s in SEEDS]) for r in rows]
        )
        print("instrument replay done")
        zoom = pd.DataFrame(
            [
                r
                for rows in pool.map(zoom_job, [(d, s, z) for d in ZOOM_DOSES for s in SEEDS for z in ZOOM_TIMES_S])
                for r in rows
            ]
        )
        print("zoom replay done")
        requests = pd.concat(
            pool.map(request_job, [(s, seed) for s in queries.REQUESTS for seed in REQUEST_SEEDS]), ignore_index=True
        )
        print("request replay done")

    instrument.to_csv(RESULTS / "recommend_instrument_replay.csv", index=False)
    zoom.to_csv(RESULTS / "recommend_zoom_replay.csv", index=False)
    instrument_summary = (
        instrument.groupby(["dose", "policy"])
        .agg(
            survey_misclassified=("survey_misclassified", "median"),
            stop_minutes=("stop_minutes", "median"),
            stopped_fraction=("stop_minutes", lambda x: float(x.notna().mean())),
            afm_tiles=("stop_n_afm", "median"),
            eds_spots=("stop_n_eds", "median"),
            value_captured=("stop_value_ratio", "mean"),
            false_positives=("stop_fp", "mean"),
            full_recall_minutes=("minutes_to_full_recall", "median"),
        )
        .reset_index()
    )
    zoom_summary = (
        zoom.groupby(["zoom_s", "arm"])
        .agg(
            runs=("seed", "size"),
            stop_minutes=("stop_minutes", "mean"),
            stop_hits=("stop_hits", "mean"),
            value_ratio=("stop_value_ratio", "mean"),
            false_positives=("stop_fp", "mean"),
            afm_tiles=("stop_n_afm", "mean"),
            zooms=("stop_n_zoom", "mean"),
        )
        .reset_index()
    )
    base = zoom[zoom.zoom_s == queries.ZOOM_S]
    comparisons = [paired(base, "native survey", "survey 8x coarser", "stop_value_ratio")]
    for zoom_s in ZOOM_TIMES_S:
        zoom_arms = zoom[(zoom.zoom_s == zoom_s) & zoom.arm.str.contains("zoom")]
        frame = pd.concat([zoom_arms, base[~base.arm.str.contains("zoom")]])  # each replay once per arm
        for b in SURVEY_BINS:
            for column in ("stop_value_ratio", "stop_minutes"):
                comparisons.append(
                    {"zoom_s": zoom_s, **paired(frame, f"survey {b}x coarser", f"survey {b}x coarser + zoom", column)}
                )
    request_summary = pd.concat(
        [
            planner.summarize(queries.REQUESTS[s](), requests[requests["sample"] == s], 5).assign(sample=s)
            for s in queries.REQUESTS
        ],
        ignore_index=True,
    )
    out = {
        "settings": {
            "instrument_doses": DOSES,
            "zoom_doses": ZOOM_DOSES,
            "zoom_times_s": ZOOM_TIMES_S,
            "survey_bins": SURVEY_BINS,
            "seeds": list(SEEDS),
            "request_seeds": list(REQUEST_SEEDS),
            "k": 5,
            "instrument_delta": 0.3,
            "request_delta": 0.2,
            "eds_spot_s": queries.EDS_SPOT_S,
            "zoom_s_default": queries.ZOOM_S,
        },
        "instrument_replay": instrument_summary.round(4).to_dict("records"),
        "zoom_replay": zoom_summary.round(4).to_dict("records"),
        "zoom_paired": comparisons,
        "request_replay": request_summary.round(4).to_dict("records"),
        "requests": {
            s: {
                "request": u.request,
                "target": u.target,
                "candidates": len(u.candidates),
                "afm_s_per_candidate": u.cost_s,
                "cost_note": u.cost_note,
            }
            for s, u in ((s, queries.REQUESTS[s]()) for s in queries.REQUESTS)
        },
        "brass_candidate_table": candidate_table(),
    }
    (RESULTS / "recommend.json").write_text(json.dumps(out, indent=1, default=float))
    print(instrument_summary.round(2).to_string())
    print(zoom_summary.round(2).to_string())
    print(
        request_summary[["sample", "policy", "minutes_to_all_top_k", "recall_when_ours_stops", "value_when_ours_stops"]]
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    main()
