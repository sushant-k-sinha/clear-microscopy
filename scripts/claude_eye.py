"""Can Claude's visual judgement of the electron images serve as a survey channel for the three requests?

Protocol (fixed before the first run, Dec 17, 2026):
- Candidates: the replay candidates of the three Task 3 requests (queries.REQUESTS: brass roughness of Cu-rich tiles,
  polymer domain protrusion, wire bundle relief), 2 um tiles.
- For each candidate, Claude Opus 5.5 sees one image: a 6 um window centred on the tile, SE on the left and the BSD
  sum on the right (SE only on the wire, which has no BSD), each scaled by the sample-wide 1st-99th percentiles, with
  the tile outlined. It returns a score from 0 to 10 for the request's property and a one-sentence reason. Three
  repeats per tile; adaptive thinking at high effort; frozen prompts; no AFM, EDS or feature values are shown.
- Metrics per sample: Spearman correlation of the mean score with the AFM truth, next to each cheap feature's; the
  repeat-to-repeat correlation; and in replay (20 starts, top 5) the median AFM minutes to the whole top 5 for the
  planner, the planner with the score added as a feature, and ranking by the score alone.
- No gate; the result is reported as found.

Writes results/claude_eye.json. Needs the challenge package in data/challenge. About $15 and 15 minutes.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import io
import json
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.stats import spearmanr

from clear_microscopy import planner, queries, stacks
from clear_microscopy.agent.session import FALLBACK_MODELS
from clear_microscopy.data import PROJECT, RESULTS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from llm_planning import cost_usd, count  # noqa: E402

MODEL, REPEATS, WINDOW_UM, PANEL_PX, K = "claude-opus-5-5", 3, 6.0, 320, 5
CHANNELS = {"brass": ("SE", "BSD sum"), "polymer": ("SE 7.5 kV", "BSD sum"), "wire": ("SE",)}
SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "number"}, "reason": {"type": "string"}},
    "required": ["score", "reason"],
    "additionalProperties": False,
}
SYSTEM = """You are looking at scanning electron microscope images to decide where an atomic force microscope (AFM) \
measurement is worth making. Each image shows a 6 um square window centred on a 2 um candidate tile, which is \
outlined in red. Score the tile for the property described below, from 0 (lowest) to 10 (highest), relative to what \
is typical for this sample, and give a one-sentence reason based on what you see."""
PROPERTY = {
    "brass": "Sample: a polished two-phase Cu-Zn brass; every candidate tile lies on the Cu-rich phase. Left: "
    "secondary electrons (SE); right: backscattered-electron sum (BSD). Property: the surface roughness inside the "
    "tile at wavelengths below 1 um (scratches, pits, relief), as the AFM would measure it.",
    "polymer": "Sample: a spin-cast blend of polystyrene (PS) and low-density polyethylene (LDPE) on silicon; LDPE "
    "domains look darker in the BSD sum. Left: secondary electrons (SE, 7.5 kV); right: backscattered-electron sum "
    "(BSD). Property: how far the LDPE domains inside the tile protrude above the surrounding matrix, as the AFM would "
    "measure it.",
    "wire": "Sample: a polished Nb3Sn superconducting wire, with Nb-rich filament bundles in a copper matrix. Only the "
    "secondary-electron (SE) image exists. Property: how far the Nb-rich bundle inside the tile stands above the "
    "surrounding copper, as the AFM would measure it.",
}


def tile_image(stack, channels, limits, row, tile_px: int) -> str:
    """Base64 PNG of the window around one tile, one panel per channel, with the tile outlined."""
    half = int(round(WINDOW_UM / stack.pixel_um / 2))
    r0, c0 = int(row.i) * tile_px + tile_px // 2, int(row.j) * tile_px + tile_px // 2
    panels = []
    for name in channels:
        image = stack.electron[name]
        lo, hi = limits[name]
        window = np.full((2 * half, 2 * half), np.nan)
        rs = slice(max(0, r0 - half), min(image.shape[0], r0 + half))
        cs = slice(max(0, c0 - half), min(image.shape[1], c0 + half))
        window[rs.start - (r0 - half) : rs.stop - (r0 - half), cs.start - (c0 - half) : cs.stop - (c0 - half)] = image[
            rs, cs
        ]
        grey = np.nan_to_num(np.clip((window - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
        panel = Image.fromarray(grey).resize((PANEL_PX, PANEL_PX), Image.NEAREST).convert("RGB")
        scale = PANEL_PX / (2 * half)
        a, b = (half - tile_px / 2) * scale, (half + tile_px / 2) * scale
        ImageDraw.Draw(panel).rectangle([a, a, b, b], outline=(220, 30, 30), width=2)
        panels.append(panel)
    sheet = Image.new("RGB", (PANEL_PX * len(panels) + 8 * (len(panels) - 1), PANEL_PX), "white")
    for k, panel in enumerate(panels):
        sheet.paste(panel, (k * (PANEL_PX + 8), 0))
    buffer = io.BytesIO()
    sheet.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def score_tile(client, sample: str, tile_id: int, image: str, repeat: int) -> dict:
    fallback = (
        {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"} if MODEL in FALLBACK_MODELS else {}
    )
    content = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image}},
        {"type": "text", "text": PROPERTY[sample] + "\n\nScore the outlined tile."},
    ]
    t0, usage = time.time(), {}
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=8000,
        system=SYSTEM,
        messages=[{"role": "user", "content": content}],
        thinking={"type": "adaptive"},
        output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
        **fallback,
    )
    count(usage, response)
    text = next((b.text for b in response.content if b.type == "text"), "")
    try:
        reply = json.loads(text)
        score, reason = float(reply["score"]), str(reply["reason"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        score, reason = np.nan, f"unparsable ({response.stop_reason})"
    return {
        "sample": sample,
        "id": tile_id,
        "repeat": repeat,
        "score": score,
        "reason": reason,
        "cost_usd": cost_usd(MODEL, usage),
        "seconds": time.time() - t0,
    }


def replay(universe, scores: pd.Series) -> dict:
    """Median minutes to the whole top 5: planner, planner with the score as a feature, ranking by the score."""
    tiles = universe.tiles.assign(claude_score=universe.tiles.id.map(scores))
    tiles["claude_score"] = tiles.claude_score.fillna(tiles.claude_score.median())
    base = dataclasses.replace(universe, tiles=tiles)
    variants = {
        "planner": (base, "ours"),
        "planner with Claude's score": (
            dataclasses.replace(base, feature_cols=list(universe.feature_cols) + ["claude_score"]),
            "ours",
        ),
        "rank by Claude's score": (dataclasses.replace(base, proxy_col="claude_score"), "greedy_proxy"),
        "rank by the obvious proxy": (base, "greedy_proxy"),
    }
    out = {}
    for name, (u, policy) in variants.items():
        runs = planner.replay(u, k=K, seeds=range(20), policies=(policy,))
        out[name] = float(np.nanmedian(runs.minutes_to_full_recall))
    return out


def main() -> None:
    import anthropic
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", nargs="+", default=list(CHANNELS))
    parser.add_argument("--limit", type=int, default=None, help="tiles per sample (smoke test)")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    load_dotenv(PROJECT / ".env")
    client = anthropic.Anthropic(max_retries=8)
    universes, jobs = {}, []
    for sample in args.samples:
        universe = queries.REQUESTS[sample]()
        stack = stacks.build(sample)
        tile_px = int(round(universe.tile_um / stack.pixel_um))
        limits = {n: tuple(np.nanpercentile(stack.electron[n], (1, 99))) for n in CHANNELS[sample]}
        candidates = universe.candidates.head(args.limit) if args.limit else universe.candidates
        universes[sample] = universe
        for row in candidates.itertuples():
            image = tile_image(stack, CHANNELS[sample], limits, row, tile_px)
            jobs += [(sample, int(row.id), image, r) for r in range(REPEATS)]

    def safe(job):
        try:
            return score_tile(client, *job)
        except Exception as exc:  # an API failure after retries is reported, not fatal to the other calls
            return {"sample": job[0], "id": job[1], "repeat": job[3], "score": np.nan, "error": repr(exc)}

    with ThreadPoolExecutor(12) as pool:
        scores = pd.DataFrame(list(pool.map(safe, jobs)))
    summary = {}
    for sample, universe in universes.items():
        s = scores[scores["sample"] == sample]
        mean = s.groupby("id").score.mean()
        c = universe.candidates.set_index("id").loc[mean.index]
        wide = s.pivot(index="id", columns="repeat", values="score")
        pairs = [spearmanr(wide[a], wide[b], nan_policy="omit").correlation for a in wide for b in wide if a < b]
        summary[sample] = {
            "tiles": int(len(mean)),
            "spearman_claude": float(spearmanr(mean, c.truth).correlation),
            "spearman_features": {f: float(spearmanr(c[f], c.truth).correlation) for f in universe.feature_cols},
            "proxy": universe.proxy_col,
            "repeat_spearman_mean": float(np.mean(pairs)),
            "minutes_to_top5": replay(universe, mean) if not args.limit else None,
            "failed_calls": int(s.score.isna().sum()),
        }
    out = {
        "protocol": __doc__.split("Protocol")[1].split("Writes")[0].strip(),
        "model": MODEL,
        "summary": summary,
        "scores": scores.drop(columns=[c for c in ("error",) if c in scores]).to_dict("records"),
        "errors": scores[scores.get("error", pd.Series(dtype=str)).notna()].to_dict("records")
        if "error" in scores
        else [],
        "cost_usd_total": float(scores.get("cost_usd", pd.Series(dtype=float)).sum()),
    }
    name = "claude_eye" if not args.limit else "claude_eye_smoke"
    (RESULTS / f"{name}.json").write_text(json.dumps(out, indent=1, default=float))
    for sample, s in summary.items():
        print(sample, {k: v for k, v in s.items() if k != "spearman_features"})
        print("   features", {k: round(v, 2) for k, v in s["spearman_features"].items()})
    print("cost", round(out["cost_usd_total"], 2))


if __name__ == "__main__":
    main()
