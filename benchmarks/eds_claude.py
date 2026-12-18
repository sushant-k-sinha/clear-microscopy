"""Does Claude add anything to the element audit on spectra of certified composition, and does it need the audit?

Protocol (fixed before the first run, Dec 17, 2026):
- Spectra: 60 drawn at random (seed 0) from the test split of benchmarks/eds_certified.py that pass its filters. The
  tests are that benchmark's, with its frozen random controls (seed 0): each certified element when more than one is
  present, and the impostors (overlap, artifact and random controls). C and O are modelled and never scored.
- Arms:
  1. peak identification and 2. the audit, both as in eds_certified.py;
  3. Claude alone: the beam energy, the live time, a table of the spectrum's peaks (local maxima of the
     background-subtracted spectrum above 3 standard deviations of the background, at most 30, with energy, net counts
     and significance) and the candidate elements in random order;
  4. Claude with tools: as arm 3, plus two tools: the X-ray lines an element emits at this beam energy, and the audit's
     test of one element against the elements assumed present (its verdict and test statistics).
- Claude Opus 5.5 and Sonnet 5.5, adaptive thinking at high effort, frozen prompts. The answer gives, for every
  candidate, whether it is present; a missing answer counts as "not present".
- Metrics: recall on certified elements and false-accept rate on impostors, overall and by impostor type, with Wilson
  intervals; tool calls per spectrum; tokens, list-price cost and wall time.
- Added after the first run: paired exact McNemar tests of each Claude arm against the audit on the same tests
  (--rescore, from the saved spectra and answers), because the recall intervals overlap.
- No gate. If arm 4 matches the audit and arm 3 does not, the language model's place is to call the audit, not to
  replace it; any other outcome is reported as found.

Writes results/eds_claude.json and results/eds_claude_transcripts.json.gz. About $25 and 20 minutes.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from discovery import mcnemar_exact
from eds_certified import NUISANCE, items, load_item, run_one, split_of
from llm_planning import cost_usd, count
from scipy import ndimage, signal

from clear_microscopy import eds, stats
from clear_microscopy.agent.session import FALLBACK_MODELS
from clear_microscopy.data import PROJECT, RESULTS

N_SPECTRA, MAX_PEAKS, MAX_TOOL_CALLS = 60, 30, 24
MODELS = ("claude-opus-5-5", "claude-sonnet-5-5")
SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "element": {"type": "string"},
                    "present": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": ["element", "present", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["answers"],
    "additionalProperties": False,
}
SYSTEM = """You are an X-ray microanalyst. You are given one energy-dispersive X-ray spectrum (silicon drift detector) \
of a specimen of unknown composition, summarised as a table of its peaks, and a list of candidate elements. For each \
candidate, decide whether the specimen contains it. Carbon and oxygen (coating, surface oxide) are always accounted \
for and are not asked about. Watch for peak overlaps between elements, Si escape peaks (1.74 keV below a strong \
parent line) and sum (pile-up) peaks. Answer for every candidate, with a short reason."""
TOOL_NOTE = """You also have two tools: the X-ray lines an element emits at this beam energy, and a statistical audit \
that fits the spectrum with the element and the elements you assume present, checks overlaps, escape and sum peaks and \
a confirming line, and returns a verdict. Use them as you see fit."""
TOOLS = [
    {
        "name": "xray_lines",
        "description": "Energies (keV) and relative weights of the lines an element emits at this beam energy.",
        "input_schema": {
            "type": "object",
            "properties": {"element": {"type": "string", "description": "element symbol, e.g. Fe"}},
            "required": ["element"],
            "additionalProperties": False,
        },
    },
    {
        "name": "audit_element",
        "description": "Test one element against the spectrum, given the elements assumed present (C and O are always "
        "included). Returns the verdict ('real', 'not detected', 'uncertain', 'misidentified ...') and its statistics.",
        "input_schema": {
            "type": "object",
            "properties": {
                "element": {"type": "string"},
                "assumed_present": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["element", "assumed_present"],
            "additionalProperties": False,
        },
    },
]


def peak_table(energy, spectrum, beam_kv: float) -> str:
    """Local maxima of the background-subtracted spectrum above 3 background standard deviations (at most 30)."""
    bin_kev = float(np.median(np.diff(energy)))
    background = ndimage.uniform_filter1d(
        ndimage.minimum_filter1d(spectrum, int(0.4 / bin_kev) | 1), int(0.4 / bin_kev) | 1
    )
    smooth = ndimage.gaussian_filter1d(spectrum - background, max(1.0, 0.05 / bin_kev))
    peaks, _ = signal.find_peaks(smooth, distance=max(1, int(0.06 / bin_kev)))
    rows = []
    for p in peaks:
        half = max(1, int(float(eds._fwhm_kev(energy[p])) / bin_kev))
        window = slice(max(0, p - half), p + half + 1)
        net, bkg = float((spectrum[window] - background[window]).sum()), float(background[window].sum())
        z = net / np.sqrt(max(bkg, 1.0))
        if z >= 3 and energy[p] <= beam_kv:
            rows.append((energy[p], net, z))
    rows = sorted(rows, key=lambda r: -r[2])[:MAX_PEAKS]
    lines = ["energy_keV,net_counts,significance"] + [f"{e:.3f},{n:.0f},{z:.1f}" for e, n, z in sorted(rows)]
    return "\n".join(lines)


def lines_for(element: str, beam_kv: float) -> dict:
    out = {}
    for name, (e, w) in eds.xray_lines().get(element, {}).items():
        letter = name[0]
        if letter in "KLM" and 0.15 <= e <= beam_kv and e * eds._EDGE_OVER_LINE[letter] < beam_kv / 1.15:
            out.setdefault(letter, []).append({"line": name, "energy_kev": round(e, 4), "weight": round(w, 4)})
    return {k: sorted(v, key=lambda r: -r["weight"])[:6] for k, v in out.items()} or {"note": "no line excited"}


def prepare(item) -> dict | None:
    """The spectrum, its tests with the frozen peak-identification and audit decisions, and Claude's inputs."""
    rows = [r for r in run_one((item, 0)) if "element" in r]
    if not rows:
        return None
    energy, counts, beam_kv, _, live_time_s, _ = load_item(item)
    keep = (energy > 0.1) & (energy < beam_kv + 0.5)
    energy, spectrum = energy[keep], np.clip(counts[keep], 0, None).astype(float)
    return {
        "name": item[0],
        "rows": rows,
        "energy": energy,
        "spectrum": spectrum,
        "beam_kv": beam_kv,
        "live_time_s": live_time_s,
    }


def run_tool(case: dict, call) -> dict:
    if call.name == "xray_lines":
        return lines_for(str(call.input.get("element", "")), case["beam_kv"])
    element = str(call.input.get("element", ""))
    matrix = [e for e in dict.fromkeys(list(call.input.get("assumed_present", [])) + list(NUISANCE)) if e != element]
    try:
        row = eds.audit_maps(
            case["spectrum"].reshape(1, 1, -1),
            case["energy"],
            [element],
            matrix,
            case["live_time_s"],
            beam_kv=case["beam_kv"],
        )[0][0]
    except Exception as exc:  # an element the fitter cannot test is reported to Claude
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {k: v for k, v in row.items() if isinstance(v, (str, int, float, bool)) or v is None}


def ask(client, case: dict, arm: str, model: str) -> dict:
    rng = np.random.default_rng(abs(hash(case["name"])) % 2**32)
    candidates = list(rng.permutation([r["element"] for r in case["rows"]]))
    text = (
        f"Beam energy {case['beam_kv']:g} kV; live time {case['live_time_s'] or 'unknown'} s.\n\nPeaks:\n"
        f"{peak_table(case['energy'], case['spectrum'], case['beam_kv'])}\n\nCandidates: {', '.join(candidates)}"
    )
    system = SYSTEM + ("\n\n" + TOOL_NOTE if arm == "claude_with_tools" else "")
    fallback = (
        {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"} if model in FALLBACK_MODELS else {}
    )
    messages, usage, calls, t0 = [{"role": "user", "content": text}], {}, 0, time.time()
    while True:
        response = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            system=system,
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
            **({"tools": TOOLS} if arm == "claude_with_tools" else {}),
            **fallback,
        )
        count(usage, response)
        messages.append({"role": "assistant", "content": response.content})
        uses = [b for b in response.content if b.type == "tool_use"]
        if response.stop_reason != "tool_use" or not uses or calls >= MAX_TOOL_CALLS:
            break
        calls += len(uses)
        results = [
            {"type": "tool_result", "tool_use_id": u.id, "content": json.dumps(run_tool(case, u), default=float)}
            for u in uses
        ]
        messages.append({"role": "user", "content": results})
    answer = next((b.text for b in response.content if b.type == "text"), "")
    try:
        present = {a["element"]: bool(a["present"]) for a in json.loads(answer)["answers"]}
    except (json.JSONDecodeError, KeyError, TypeError):
        present = {}
    return {
        "name": case["name"],
        "arm": arm,
        "model": model,
        "present": present,
        "tool_calls": calls,
        "usage": usage,
        "cost_usd": cost_usd(model, usage),
        "seconds": time.time() - t0,
        "answer": answer,
    }


def rates(df: pd.DataFrame, column: str) -> dict:
    true, impostor = df[df.role == "true"], df[df.role != "true"]
    out = {
        "recall": stats.wilson_interval(int(true[column].sum()), len(true)),
        "n_true": len(true),
        "false_accept": stats.wilson_interval(int(impostor[column].sum()), len(impostor)),
        "n_impostor": len(impostor),
    }
    for role in ("overlap", "artifact", "random"):
        sub = df[df.role == role]
        out[f"false_accept_{role}"] = float(sub[column].mean()) if len(sub) else float("nan")
    out["recall_point"] = float(true[column].mean())
    out["false_accept_point"] = float(impostor[column].mean())
    return out


def rescore(name: str) -> None:
    """Paired comparisons with the audit, rebuilt from the saved spectra list and answers."""
    out = json.loads((RESULTS / f"{name}.json").read_text())
    with gzip.open(RESULTS / f"{name}_transcripts.json.gz", "rt") as fh:
        answers = {(r["name"], r["arm"], r["model"]): r["present"] for r in json.load(fh) if not r.get("error")}
    lookup = {item[0]: item for item in items()}
    with ThreadPoolExecutor(8) as pool:
        tests = pd.DataFrame(
            [
                dict(r, spectrum=n)
                for n in out["spectra"]
                for r in pool.submit(run_one, (lookup[n], 0)).result()
                if "element" in r
            ]
        )
    paired = {}
    for arm, model in sorted({(a, m) for _, a, m in answers}):
        claude = np.array(
            [answers.get((n, arm, model), {}).get(e, False) for n, e in zip(tests.spectrum, tests.element, strict=True)]
        )
        for group, mask in (("certified", tests.role == "true"), ("impostors", tests.role != "true")):
            audit, own = tests.audit[mask].to_numpy(bool), claude[mask.to_numpy()]
            b, c = int((own & ~audit).sum()), int((~own & audit).sum())
            paired[f"{arm} | {model} | {group}"] = {
                "claude_only": b,
                "audit_only": c,
                "mcnemar_exact_p": mcnemar_exact(b, c),
            }
    out["paired_with_audit"] = paired
    (RESULTS / f"{name}.json").write_text(json.dumps(out, indent=1, default=float))
    print(pd.DataFrame(paired).T.to_string())


def main() -> None:
    import anthropic
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=N_SPECTRA)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--name", default="eds_claude")
    parser.add_argument("--rescore", action="store_true", help="add paired tests against the audit and stop")
    args = parser.parse_args()
    if args.rescore:
        rescore(args.name)
        return
    warnings.filterwarnings("ignore")
    load_dotenv(PROJECT / ".env")
    client = anthropic.Anthropic(max_retries=8)
    test = [item for item in items() if split_of(item[0]) == "test"]
    cases = []
    for k in np.random.default_rng(0).permutation(len(test)):
        case = prepare(test[k])
        if case is not None:
            cases.append(case)
        if len(cases) == args.n:
            break
    jobs = [(c, arm, m) for c in cases for arm in ("claude_alone", "claude_with_tools") for m in args.models]

    def safe(job):
        try:
            return ask(client, *job)
        except Exception as exc:  # an API failure after retries is reported, not fatal to the other runs
            return {"name": job[0]["name"], "arm": job[1], "model": job[2], "error": repr(exc)}

    with ThreadPoolExecutor(12) as pool:
        runs = list(pool.map(safe, jobs))
    tests = pd.DataFrame([dict(r, spectrum=c["name"]) for c in cases for r in c["rows"]])
    summary = {"peak identification": rates(tests, "naive"), "audit": rates(tests, "audit")}
    for run in runs:
        if "error" in run:
            continue
        key = f"{run['arm']} | {run['model']}"
        mask = tests.spectrum == run["name"]
        tests.loc[mask, key] = [run["present"].get(e, False) for e in tests.loc[mask, "element"]]
    for key in [c for c in tests.columns if " | " in c]:
        done = tests[key].notna()
        summary[key] = rates(tests[done].assign(**{key: tests.loc[done, key].astype(bool)}), key)
        own = [r for r in runs if "error" not in r and f"{r['arm']} | {r['model']}" == key]
        summary[key].update(
            spectra=len(own),
            tool_calls_mean=float(np.mean([r["tool_calls"] for r in own])),
            cost_usd=float(sum(r["cost_usd"] for r in own)),
            seconds_median=float(np.median([r["seconds"] for r in own])),
        )
    out = {
        "protocol": __doc__.split("Protocol")[1].split("Writes")[0].strip(),
        "spectra": [c["name"] for c in cases],
        "summary": summary,
        "errors": [r for r in runs if "error" in r],
        "cost_usd_total": float(sum(r.get("cost_usd", 0.0) for r in runs)),
    }
    (RESULTS / f"{args.name}.json").write_text(json.dumps(out, indent=1, default=float))
    with gzip.open(RESULTS / f"{args.name}_transcripts.json.gz", "wt") as fh:
        json.dump(
            [
                {k: r.get(k) for k in ("name", "arm", "model", "present", "tool_calls", "usage", "answer", "error")}
                for r in runs
            ],
            fh,
            default=float,
        )
    table = {
        k: {m: v[m] for m in ("recall_point", "false_accept_point", "false_accept_overlap", "false_accept_artifact")}
        for k, v in summary.items()
    }
    print(pd.DataFrame(table).T.round(3).to_string())


if __name__ == "__main__":
    main()
