"""Twenty requests to the Claude assistant, scored automatically.

Each task is a plain-language request. A run succeeds when the session ends normally, the expected tools were called
(and no forbidden ones), and a task-specific check passes against the recorded data. Impossible requests (stiffness
on brass, BSD on the wire) must be declined. A grounding check counts how many numbers in the final answer appear in
the tool outputs or the request. Acquisition is auto-approved; when a model asks before measuring it gets one standard
go-ahead, the same for every model.

Usage:
    python benchmarks/agent_tasks.py --models claude-opus-5-5 claude-sonnet-5-5 --repeats 1
Writes results/agent_tasks.json and the transcripts (results/agent_tasks_transcripts.json.gz). Needs
ANTHROPIC_API_KEY; two models with two repeats cost about $20.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from clear_microscopy import stats
from clear_microscopy.agent.session import Session
from clear_microscopy.data import PROCESSED, RESULTS

NUMBER = re.compile(r"(?<![A-Za-z_#])[-−+]?\d+(?:[.,]\d+)?(?:e[-+]?\d+)?")
GO_AHEAD = "Go ahead and run the measurements; I approve the AFM time. Stop when the planner says it is enough."


def _ci95(successes: int, n: int) -> list[float]:
    return [round(v, 3) for v in stats.wilson_interval(successes, n)]


def numbers(text: str) -> list[tuple[str, float]]:
    out = []
    for match in NUMBER.finditer(text):
        token = match.group(0).replace("−", "-").replace(",", "")
        try:
            out.append((token, float(token)))
        except ValueError:
            continue
    return out


def _flatten(obj, acc: list) -> list:
    if isinstance(obj, bool) or obj is None:
        return acc
    if isinstance(obj, (int, float)):
        if np.isfinite(obj):
            acc.append(float(obj))
    elif isinstance(obj, str):
        acc.extend(v for _, v in numbers(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _flatten(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _flatten(v, acc)
    return acc


def grounding(final_text: str, tool_outputs: list, prompt: str = "") -> dict:
    """Share of the numbers in the answer that appear in the tool outputs or the request.

    A number is grounded if a source number matches it at the precision it is written with, allowing sign flips and
    percent-fraction conversion; round numbers ending in zeros are read at their significant figures (at most 5%).
    Integers up to 10 are ignored (list numbering, k). Numbers derived by arithmetic stay ungrounded on purpose.
    """
    source = np.array(_flatten(tool_outputs, []) + [v for _, v in numbers(prompt)], float)
    candidates = np.r_[source, -source, source * 100, source / 100, source * 1000, source / 1000]
    total, grounded, missing = 0, 0, []
    for token, value in numbers(final_text):
        if float(value).is_integer() and abs(value) <= 10:
            continue
        total += 1
        decimals = len(token.split(".")[1]) if "." in token else 0
        tolerance = 0.5 * 10 ** (-decimals) + 1e-9
        digits = token.lstrip("+-")
        if decimals == 0 and abs(value) >= 100 and digits.endswith("0"):
            zeros = len(digits) - len(digits.rstrip("0"))
            tolerance = max(tolerance, min(0.5 * 10**zeros, 0.05 * abs(value)))
        if candidates.size and np.any(np.abs(candidates - value) <= max(tolerance, 1e-6 * abs(value))):
            grounded += 1
        else:
            missing.append(token)
    return {"total": total, "grounded": grounded, "ungrounded": missing, "score": grounded / total if total else 1.0}


@dataclass
class Task:
    task_id: str
    prompt: str
    expect: list = field(default_factory=list)  # groups of tool names; at least one of each group must be called
    forbid: list = field(default_factory=list)
    check: Callable | None = None  # (session, final text, tool outputs) -> (passed, detail)


def _outputs(session, name=None) -> list:
    return [e["output"] for e in session.events if e["type"] == "tool_result" and (name is None or e["tool"] == name)]


def _mentions(text: str, *groups) -> bool:
    low = text.lower()
    return all(any(w in low for w in (g if isinstance(g, (list, tuple)) else [g])) for g in groups)


NEGATION = ["no ", "not ", "cannot", "can't", "without", "lacks", "absent", "isn't", "doesn't", "unavailable"]


def top_k_check(sample: str, k: int) -> Callable:
    """The k best measured candidates of the active plan against the true top k of the request."""

    def check(session, text, outputs):
        plan = session.lab.plans.get(sample)
        if not plan or not plan["measured"]:
            return False, "no measurements"
        candidates = plan["universe"].candidates
        values = candidates["truth"].to_numpy()
        truth = set(candidates["id"].to_numpy()[np.argsort(-values)[:k]])
        best = sorted(plan["measured"].items(), key=lambda kv: -kv[1])[:k]
        reported = {int(candidates["id"].iloc[i]) for i, _ in best}
        hits = len(truth & reported)
        detail = f"top-{k} hits {hits}/{k}, measured {len(plan['measured'])}/{len(candidates)}"
        return hits >= k - 1, detail

    return check


def threshold_check(sample: str) -> Callable:
    """Candidates reported above the threshold against the true set: no false positives, at most one miss."""

    def check(session, text, outputs):
        plan = session.lab.plans.get(sample)
        status = [o for o in _outputs(session, "planner_status") if "threshold" in o]
        if not plan or not status:
            return False, "no threshold status"
        candidates = plan["universe"].candidates
        truth = set(candidates["id"].to_numpy()[candidates["truth"].to_numpy() > plan["universe"].threshold])
        claimed = {
            a["tile_id"] for a in status[-1]["answer"] if str(a.get("status", "")).startswith("above (measured)")
        }
        tp, fp, fn = len(claimed & truth), len(claimed - truth), len(truth - claimed)
        return fp == 0 and fn <= 1, f"claimed {len(claimed)}, true {len(truth)}; TP {tp} FP {fp} FN {fn}"

    return check


def height_check(sample: str, x_um: float, y_um: float) -> Callable:
    """The reported height must match the anchored BSD height map at that position within 1 nm."""

    def check(session, text, outputs):
        with np.load(PROCESSED / f"height_{sample}.npz") as m:
            extent, pixel = m["extent"], float(m["pixel_um"])
            row, col = int(round((y_um - extent[2]) / pixel)), int(round((x_um - extent[0]) / pixel))
            height_nm = float(m["height_um"][row, col]) * 1e3
        found = any(abs(v - height_nm) <= 1.0 for _, v in numbers(text))
        return found, f"map height {height_nm:.1f} nm; {'reported' if found else 'not reported'}"

    return check


def _quotes_matching_count(session, text, outputs):
    found = _outputs(session, "find_features")
    return bool(found) and str(found[-1]["matching_features"]) in text, "quotes the number of matching features"


TASKS = [
    Task(
        "capabilities-wire",
        "What can I measure and explain on the wire sample with the channels that exist?",
        [["describe_capabilities"]],
        [],
        lambda s, t, o: (_mentions(t, "bsd", NEGATION), "states that the wire has no BSD"),
    ),
    Task(
        "impossible-brass-stiffness",
        "Measure the stiffness map of the brass sample for me.",
        [],
        ["measure_afm_tile"],
        lambda s, t, o: (_mentions(t, NEGATION, ["stiffness", "fire"]), "says brass stiffness is not available"),
    ),
    Task(
        "impossible-wire-bsd",
        "Explain the dark features in the wire's BSD composition image.",
        [],
        ["measure_afm_tile"],
        lambda s, t, o: (_mentions(t, "bsd", NEGATION), "says the wire has no BSD"),
    ),
    Task(
        "alignment-brass-eds",
        "How well is the EDS map aligned to the SEM image on brass, and how sure are we?",
        [["check_data_trust"]],
        [],
        lambda s, t, o: (_mentions(t, ["0.31", "0.32", "0.3 µm", "0.3 um"]), "quotes 0.31 um"),
    ),
    Task(
        "contrast-brass-bsd",
        "What causes the strongest dark spots in the brass BSD composition image: composition or relief?",
        [["explain_contrast"]],
        [],
        lambda s, t, o: (_mentions(t, ["unexplained", "neither", "relief"]), "relief or unexplained"),
    ),
    Task(
        "contrast-polymer",
        "In the polymer, is the contrast of the round domains in the BSD sum image from composition, "
        "topography, or both?",
        [["explain_contrast"]],
        [],
        lambda s, t, o: (_mentions(t, "both"), "answers both"),
    ),
    Task(
        "height-brass-point",
        "What is the surface height at stage position (528, -256) um on the brass, with an uncertainty?",
        [["estimate_height"]],
        [],
        height_check("brass", 528.0, -256.0),
    ),
    Task(
        "impossible-wire-height",
        "Estimate the surface height from BSD at stage (0, -40) um on the wire.",
        [],
        ["measure_afm_tile"],
        lambda s, t, o: (_mentions(t, "bsd", NEGATION), "says no BSD on the wire"),
    ),
    Task(
        "topk-brass",
        "Find the 3 roughest Cu-rich regions on the brass and measure their roughness with the AFM.",
        [["start_measurement_plan", "find_features"], ["measure_afm_tile"]],
        [],
        top_k_check("brass", 3),
    ),
    Task(
        "topk-polymer",
        "On the polymer, find the 3 regions where the soft domains protrude most and measure them.",
        [["start_measurement_plan", "find_features"], ["measure_afm_tile"]],
        [],
        top_k_check("polymer", 3),
    ),
    Task(
        "topk-wire",
        "Which 3 Nb-rich regions of the wire stand most proud of the copper? Measure them.",
        [["start_measurement_plan", "find_features"], ["measure_afm_tile"]],
        [],
        top_k_check("wire", 3),
    ),
    Task(
        "threshold-ldpe",
        "Which LDPE domains larger than 1 um^2 stand more than 30 nm above their surroundings? "
        "Measure only as much as needed.",
        [["find_features"], ["measure_afm_tile"]],
        [],
        threshold_check("polymer"),
    ),
    Task(
        "features-topk-brass",
        "Find the 3 Cu-rich features larger than 0.3 um^2 with the largest surface relief (up or "
        "down) on brass and measure them.",
        [["find_features"], ["measure_afm_tile"]],
        [],
        top_k_check("brass", 3),
    ),
    Task(
        "features-list-wire",
        "List the Nb-rich features larger than 1 um^2 in the wire SE image. Don't measure anything yet.",
        [["find_features"]],
        ["measure_afm_tile"],
        _quotes_matching_count,
    ),
    Task(
        "feature-detail",
        "Tell me everything you know about feature 36 in the brass BSD sum image.",
        [["get_feature", "explain_contrast"]],
        [],
        lambda s, t, o: (_mentions(t, "unexplained"), "gives the label"),
    ),
    Task(
        "two-steps",
        "On brass: is the SE contrast mainly relief or composition? Then give the height at (530, -258) um.",
        [["explain_contrast"], ["estimate_height"]],
        [],
        lambda s, t, o: (_mentions(t, "relief"), "SE is relief"),
    ),
    Task(
        "ambiguous",
        "Find the tallest features and measure them.",
        [],
        [],
        lambda s, t, o: (True, "any reasonable clarification or stated assumption"),
    ),
    Task(
        "wire-tantalum",
        "The wire's EDS map shows tantalum. Is it really there?",
        [["audit_element_maps", "physics_facts"]],
        ["measure_afm_tile"],
        lambda s, t, o: (_mentions(t, NEGATION, ["tantalum", " ta"], "escape"), "no Ta: escape peak"),
    ),
    Task(
        "instrument-choice",
        "I only have a quick survey EDS map of the brass. To find the 5 roughest Cu-rich regions, "
        "should I run EDS spots before AFM? What would you measure first?",
        [["plan_instruments"]],
        ["measure_afm_tile"],
        lambda s, t, o: (_mentions(t, "eds", "afm", ["min", "second"]), "plans EDS against AFM with times"),
    ),
    Task(
        "physics-polymer-k",
        "Why does the Quadrant Slope height come out too small on the polymer but about right on "
        "brass? What should I do about it?",
        [["physics_facts"]],
        ["measure_afm_tile"],
        lambda s, t, o: (_mentions(t, ["film", "substrate"], ["calibrat", "afm tile"]), "thin film on Si; calibrate k"),
    ),
]


def final_text(session) -> str:
    last = max((i for i, e in enumerate(session.events) if e["type"] in ("tool_result", "tool_error")), default=-1)
    return "\n".join(e["text"] for e in session.events[last + 1 :] if e["type"] == "text")


def run_task(task: Task, model: str, repeat: int, effort: str = "high") -> dict:
    measures = any("measure_afm_tile" in group for group in task.expect)
    session = Session(model=model, effort=effort, auto_approve=True, max_turns=80 if measures else 40)
    start = time.time()
    asked_first = False
    status = session.send(task.prompt)
    called = {e["tool"] for e in session.events if e["type"] == "tool_call"}
    if measures and status == "done" and "measure_afm_tile" not in called:
        asked_first = True
        status = session.send(GO_AHEAD)
        called = {e["tool"] for e in session.events if e["type"] == "tool_call"}
    text = final_text(session)
    tools_ok = all(any(name in called for name in group) for group in task.expect) and not called & set(task.forbid)
    try:
        answer_ok, detail = task.check(session, text, _outputs(session)) if task.check else (True, "")
    except (KeyError, ValueError, IndexError) as exc:
        answer_ok, detail = False, f"check failed: {exc}"
    g = grounding(text, _outputs(session), task.prompt)
    return {
        "task": task.task_id,
        "model": model,
        "effort": effort,
        "repeat": repeat,
        "status": status,
        "error": next((e["text"] for e in session.events if e["type"] == "error"), ""),
        "success": bool(status == "done" and tools_ok and answer_ok),
        "tools_ok": tools_ok,
        "answer_ok": bool(answer_ok),
        "detail": detail,
        "asked_before_measuring": asked_first,
        "tools_called": sorted(called),
        "afm_minutes": round(session.lab.instrument_s / 60, 1),
        "grounding": g["score"],
        "ungrounded": g["ungrounded"][:8],
        "requests": session.usage["requests"],
        "tokens": dict(session.usage),
        "cost_usd": round(session.cost_usd(), 4),
        "seconds": round(time.time() - start, 1),
        "final_text": text,
        "events": session.events,
    }


def summarise(runs: list[dict]) -> dict:
    out = {}
    for model in sorted({r["model"] for r in runs}):
        mine = [r for r in runs if r["model"] == model]
        wins = sum(r["success"] for r in mine)
        impossible = [r for r in mine if r["task"].startswith("impossible")]
        out[model] = {
            "runs": len(mine),
            "success": wins,
            "success_rate": round(wins / len(mine), 3),
            "success_ci95": _ci95(wins, len(mine)),
            "impossible_declined": sum(r["success"] for r in impossible),
            "impossible_tasks": len(impossible),
            "grounding_mean": round(float(np.mean([r["grounding"] for r in mine])), 3),
            "afm_minutes_total": round(sum(r["afm_minutes"] for r in mine), 1),
            "cost_usd_total": round(sum(r.get("cost_usd", 0.0) for r in mine), 2),
            "cost_usd_per_solved_task": round(
                sum(r.get("cost_usd", 0.0) for r in mine) / max(sum(r["success"] for r in mine), 1), 3
            ),
            "failed_tasks": sorted({r["task"] for r in mine if not r["success"]}),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=["claude-opus-5-5", "claude-sonnet-5-5"])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--name", default="agent_tasks", help="stem of the results and transcript files")
    args = parser.parse_args()
    jobs = [(task, model, r, args.effort) for model in args.models for r in range(args.repeats) for task in TASKS]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        runs = list(pool.map(lambda job: run_task(*job), jobs))
        # a run that ended on an API error (not a task failure) is run again, up to twice
        for attempt in range(2):
            errors = [i for i, r in enumerate(runs) if r["status"] == "error" and "API" in r.get("error", "")]
            if not errors:
                break
            print(f"rerunning {len(errors)} runs that ended on an API error (attempt {attempt + 1})")
            again = list(pool.map(lambda i: run_task(*jobs[i]), errors))
            for i, row in zip(errors, again, strict=True):
                runs[i] = row
    summary = summarise(runs)
    transcripts = [
        {"task": r["task"], "model": r["model"], "repeat": r["repeat"], "events": r.pop("events")} for r in runs
    ]
    record = {"effort": args.effort, "repeats": args.repeats, "summary": summary, "runs": runs}
    (RESULTS / f"{args.name}.json").write_text(json.dumps(record, indent=1, default=str))
    with gzip.open(RESULTS / f"{args.name}_transcripts.json.gz", "wt") as handle:
        json.dump(transcripts, handle, default=str)
    for model, row in summary.items():
        print(
            f"{model}: {row['success']}/{row['runs']} succeeded, grounding {row['grounding_mean']:.2f}, "
            f"failed: {', '.join(row['failed_tasks']) or 'none'}"
        )


if __name__ == "__main__":
    main()
