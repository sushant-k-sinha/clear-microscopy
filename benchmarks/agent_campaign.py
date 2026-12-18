"""An open-ended campaign, repeated: does Claude reach the same conclusions about each sample every time?

Protocol (fixed before the first run, Dec 17, 2026):
- One open instruction per sample: "Characterise the <sample>: check the data, explain the contrast, measure what
  matters with the AFM (at most 8 tiles), and finish with a short lab notebook entry." AFM tiles are approved
  automatically and logged.
- Five runs per sample with Claude Opus 5.5 at effort high.
- Key conclusions, listed per sample before any run from the analysis in notebooks 01-04, each scored present when any
  of its phrases appears in the final notebook entry (case-insensitive):
  - brass: composition comes from EDS; the BSD contrast is mostly relief; Cu-rich regions are identified;
  - polymer: LDPE domains protrude; EDS sees only the silicon substrate; FIRE stiffness is uncalibrated;
  - wire: the tantalum map is a silicon escape peak; the Nb-rich bundles stand proud of the copper; the AFM scan is
    20 um, not 60 um.
- Reported: per conclusion, the share of runs that reach it; per run, AFM minutes, cost, and numbers not traced to a
  tool output.

Writes results/agent_campaign.json and the transcripts (results/agent_runs/campaign_<sample>_<run>.json). Needs
ANTHROPIC_API_KEY in .env. About $10 and ten minutes.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from agent_tasks import _outputs, final_text, grounding

from clear_microscopy.agent.session import RUNS, Session
from clear_microscopy.data import RESULTS

INSTRUCTION = (
    "Characterise the {sample}: check the data, explain the contrast, measure what matters with the AFM (at most 8 "
    "tiles), and finish with a short lab notebook entry."
)
CONCLUSIONS = {
    "brass": {
        "composition from EDS": ("eds", "zn ratio", "zn/(cu+zn)", "energy-dispersive"),
        "BSD contrast mostly relief": ("relief", "topograph"),
        "Cu-rich regions identified": ("cu-rich", "cu rich", "alpha phase", "α phase", "α-phase"),
    },
    "polymer": {
        "LDPE domains protrude": ("protrud", "stand proud", "raised", "higher than the", "above the matrix"),
        "EDS sees only the substrate": ("substrate", "only si", "silicon only", "only the silicon"),
        "FIRE uncalibrated": ("uncalibrated", "not calibrated", "relative stiffness", "rank only"),
    },
    "wire": {
        "tantalum is an escape peak": ("escape",),
        "Nb bundles stand proud": ("stand proud", "protrud", "raised", "above the cu", "above the copper"),
        "AFM scan is 20 um": ("20 µm", "20 um", "20-µm", "20µm"),
    },
}


def run_campaign(sample: str, run: int) -> dict:
    session = Session(model="claude-opus-5-5", auto_approve=True, max_turns=80)
    status = session.send(INSTRUCTION.format(sample=sample))
    text = final_text(session)
    lower = text.lower()
    reached = {name: any(p in lower for p in phrases) for name, phrases in CONCLUSIONS[sample].items()}
    session.save(f"campaign_{sample}_{run}")
    g = grounding(text, _outputs(session), INSTRUCTION)
    return {
        "sample": sample,
        "run": run,
        "status": status,
        "reached": reached,
        "afm_minutes": round(session.lab.instrument_s / 60, 1),
        "tiles": sum(1 for e in session.events if e["type"] == "tool_call" and e["tool"] == "measure_afm_tile"),
        "untraced_numbers": g["ungrounded"][:8],
        "cost_usd": round(session.cost_usd(), 4),
        "final_text": text,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    jobs = [(sample, run) for sample in CONCLUSIONS for run in range(args.runs)]
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        runs = list(pool.map(lambda job: run_campaign(*job), jobs))
    summary = {
        sample: {
            name: sum(r["reached"][name] for r in runs if r["sample"] == sample) / args.runs
            for name in CONCLUSIONS[sample]
        }
        for sample in CONCLUSIONS
    }
    record = {"instruction": INSTRUCTION, "conclusions": CONCLUSIONS, "summary": summary, "runs": runs}
    (RESULTS / "agent_campaign.json").write_text(json.dumps(record, indent=1, default=str))
    print(json.dumps(summary, indent=1))
    print("cost", round(sum(r["cost_usd"] for r in runs), 2), "transcripts in", RUNS)


if __name__ == "__main__":
    main()
