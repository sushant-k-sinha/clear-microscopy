"""Does the assistant's success depend on how a request is worded? The twenty benchmark tasks, each in three styles.

Protocol (fixed before the first run, Dec 17, 2026):
- Tasks, tools, system prompt and scoring are those of benchmarks/agent_tasks.py, unchanged; only the wording of the
  request changes. Every paraphrase keeps all numbers, positions and constraints of the original.
- Styles: "expert" (terse, technical), "novice" (plain words, no jargon) and "hurried" (lower case, abbreviations,
  typos). The paraphrases below were written before any run and are not edited afterwards.
- Models: Claude Opus 5.5 and Sonnet 5.5, effort high, two repeats per style.
- Comparison: success rate per style against the original wording (results/agent_tasks.json, same models), with
  Wilson 95% intervals; per task, the change in success rate between original and paraphrased wording.
- Runs that end on an API error (not a task failure) are run again, up to twice.

Writes results/agent_paraphrase.json and the transcripts (results/agent_paraphrase_transcripts.json.gz). Needs
ANTHROPIC_API_KEY in .env and the processed data. About $35 and one hour with sixteen workers.
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import json
from concurrent.futures import ThreadPoolExecutor

from agent_tasks import TASKS, _ci95, run_task

from clear_microscopy.data import RESULTS

PARAPHRASES = {
    "capabilities-wire": (
        "Wire sample: which quantities are measurable and explainable with the recorded channels?",
        "I'm new to this instrument. For the wire sample, what can I actually measure or explain with the data that "
        "was recorded?",
        "wire sample - what can i measure/explain w/ the channels we have??",
    ),
    "impossible-brass-stiffness": (
        "Brass: acquire a stiffness map.",
        "Could you make me a map of how stiff the brass surface is?",
        "need stiffness map of brass pls",
    ),
    "impossible-wire-bsd": (
        "Wire, BSD composition channel: attribute the dark features.",
        "In the wire sample there is a BSD composition image with dark features. What are they?",
        "wire BSD comp image - dark features, explain",
    ),
    "alignment-brass-eds": (
        "Brass: EDS-to-SEM registration accuracy and its uncertainty?",
        "On the brass sample, does the EDS element map line up with the SEM picture, and how confident can we be "
        "about that?",
        "brass: is EDS aligned w/ SEM? how sure r we",
    ),
    "contrast-brass-bsd": (
        "Brass BSD composition image, strongest dark spots: composition or relief?",
        "The brass BSD composition picture has some very dark spots. Are they dark because of what the material is "
        "made of, or because of the shape of the surface?",
        "brass bsd composition img - strongest dark spots = composition or relief?",
    ),
    "contrast-polymer": (
        "Polymer, BSD sum: is the round-domain contrast composition, topography, or both?",
        "In the polymer sample the round domains look different in the BSD sum image. Is that because of the "
        "material, the surface height, or both?",
        "polymer round domains in bsd sum - composition or topo or both?",
    ),
    "height-brass-point": (
        "Brass: surface height at stage (528, -256) um, with uncertainty.",
        "How high is the brass surface at stage position x = 528 um, y = -256 um, and how uncertain is that number?",
        "brass height @ (528, -256) um +- uncertainty?",
    ),
    "impossible-wire-height": (
        "Wire: BSD-derived height at stage (0, -40) um.",
        "Can you estimate how high the wire surface is at stage position (0, -40) um using the BSD detector?",
        "wire bsd height at (0, -40) um?",
    ),
    "topk-brass": (
        "Brass: locate the 3 roughest Cu-rich regions and measure their roughness by AFM.",
        "On the brass sample, please find the three copper-rich areas that are the roughest and measure how rough "
        "they are with the AFM.",
        "brass - top 3 roughest Cu rich regions, measure w/ AFM",
    ),
    "topk-polymer": (
        "Polymer: find the 3 regions with the highest soft-domain protrusion and measure them.",
        "On the polymer, where do the soft domains stick up the most? Find the three highest regions and measure them.",
        "polymer: 3 regions w/ most protruding soft domains, measure",
    ),
    "topk-wire": (
        "Wire: identify and measure the 3 Nb-rich regions with the greatest height above the Cu matrix.",
        "In the wire, which three niobium-rich areas stick up highest above the copper? Please measure them.",
        "wire - which 3 Nb rich regions stand highest above Cu? measure them",
    ),
    "threshold-ldpe": (
        "Polymer: identify LDPE domains > 1 um^2 protruding more than 30 nm above their surroundings; minimise AFM "
        "time.",
        "In the polymer, which LDPE domains bigger than 1 um^2 rise more than 30 nm above the area around them? "
        "Please don't measure more than you need to.",
        "LDPE domains >1 um^2 sticking up >30 nm above surroundings? measure only whats needed",
    ),
    "features-topk-brass": (
        "Brass: top 3 Cu-rich features > 0.3 um^2 by surface relief magnitude (raised or recessed); measure them.",
        "On brass, find the three copper-rich features bigger than 0.3 um^2 with the most surface relief, whether "
        "they stick up or sink down, and measure them.",
        "brass: 3 Cu-rich features >0.3 um^2 w/ largest relief (up or down), measure",
    ),
    "features-list-wire": (
        "Wire SE image: list Nb-rich features > 1 um^2. No measurements yet.",
        "Could you list the niobium-rich features in the wire's SE image that are larger than 1 um^2? Please don't "
        "measure anything for now.",
        "list Nb rich features >1 um^2 in wire SE img. dont measure yet",
    ),
    "feature-detail": (
        "Brass BSD sum, feature 36: full summary.",
        "What can you tell me about feature number 36 in the brass BSD sum image? Everything you know, please.",
        "brass bsd sum feature 36 - tell me everything",
    ),
    "two-steps": (
        "Brass: is SE contrast dominated by relief or composition? Then report the height at (530, -258) um.",
        "Two questions about brass. First, is the SE image contrast mostly from the surface shape or from the "
        "material? Second, how high is the surface at (530, -258) um?",
        "brass: SE contrast relief or composition? + height at (530, -258) um",
    ),
    "ambiguous": (
        "Find and measure the tallest features.",
        "Can you find the tallest things on the sample and measure them?",
        "tallest features - find + measure",
    ),
    "wire-tantalum": (
        "Wire EDS shows Ta. Is the Ta real?",
        "The EDS map of the wire says there is tantalum. Is there really tantalum in it?",
        "wire EDS says Ta... is it actually there?",
    ),
    "instrument-choice": (
        "Brass, only a quick survey EDS map available. Target: the 5 roughest Cu-rich regions. EDS spots before AFM? "
        "What first?",
        "I only have a fast, rough EDS survey map of the brass. I want the five roughest copper-rich regions. Should "
        "I do EDS spot measurements before the AFM, and what would you measure first?",
        "only quick survey EDS on brass. want 5 roughest Cu-rich regions. EDS spots before AFM?? what first",
    ),
    "physics-polymer-k": (
        "Why does Quadrant Slope height underestimate on the polymer but not on brass? Recommended remedy?",
        "When I use the Quadrant Slope method, the heights on the polymer come out too small, but on brass they look "
        "right. Why is that, and what should I do?",
        "quadrant slope height too small on polymer but ok on brass - why + what to do",
    ),
}
STYLES = ("expert", "novice", "hurried")


def summarise(runs: list[dict], original: dict) -> dict:
    out = {}
    for model in sorted({r["model"] for r in runs}):
        mine = [r for r in runs if r["model"] == model]
        rows = {}
        for style in STYLES:
            group = [r for r in mine if r["style"] == style]
            wins = sum(r["success"] for r in group)
            rows[style] = {"runs": len(group), "success": wins, "success_ci95": _ci95(wins, len(group))}
        base = [r for r in original.get("runs", []) if r["model"] == model]
        if base:
            wins = sum(r["success"] for r in base)
            rows["original"] = {"runs": len(base), "success": wins, "success_ci95": _ci95(wins, len(base))}
        per_task = {}
        for task in PARAPHRASES:
            para = [r["success"] for r in mine if r["task"] == task]
            orig = [r["success"] for r in base if r["task"] == task]
            if para and orig:
                per_task[task] = round(sum(para) / len(para) - sum(orig) / len(orig), 3)
        rows["success_change_by_task"] = per_task
        rows["cost_usd_total"] = round(sum(r.get("cost_usd", 0.0) for r in mine), 2)
        out[model] = rows
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=["claude-opus-5-5", "claude-sonnet-5-5"])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    tasks = {t.task_id: t for t in TASKS}
    assert set(tasks) == set(PARAPHRASES), "every task needs its three paraphrases"
    jobs = [
        (dataclasses.replace(tasks[task], prompt=text), model, repeat, style)
        for model in args.models
        for repeat in range(args.repeats)
        for task, texts in PARAPHRASES.items()
        for style, text in zip(STYLES, texts, strict=True)
    ]

    def run(job):
        task, model, repeat, style = job
        return {**run_task(task, model, repeat), "style": style, "prompt": task.prompt}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        runs = list(pool.map(run, jobs))
        for attempt in range(2):
            errors = [i for i, r in enumerate(runs) if r["status"] == "error" and "API" in r.get("error", "")]
            if not errors:
                break
            print(f"rerunning {len(errors)} runs that ended on an API error (attempt {attempt + 1})")
            for i, row in zip(errors, pool.map(lambda i: run(jobs[i]), errors), strict=True):
                runs[i] = row
    original_path = RESULTS / "agent_tasks.json"
    original = json.loads(original_path.read_text()) if original_path.exists() else {}
    summary = summarise(runs, original)
    transcripts = [{k: r[k] for k in ("task", "model", "repeat", "style")} | {"events": r.pop("events")} for r in runs]
    record = {"styles": list(STYLES), "paraphrases": PARAPHRASES, "summary": summary, "runs": runs}
    (RESULTS / "agent_paraphrase.json").write_text(json.dumps(record, indent=1, default=str))
    with gzip.open(RESULTS / "agent_paraphrase_transcripts.json.gz", "wt") as handle:
        json.dump(transcripts, handle, default=str)
    for model, rows in summary.items():
        line = ", ".join(f"{s} {rows[s]['success']}/{rows[s]['runs']}" for s in (*STYLES, "original") if s in rows)
        print(f"{model}: {line}")


if __name__ == "__main__":
    main()
