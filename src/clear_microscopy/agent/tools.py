"""Typed tools for the Claude assistant.

Each tool wraps the package's analysis code or the results its scripts saved, and returns a compact JSON-ready dict
that carries every number the assistant may quote. Nothing here writes or runs instrument code. The one acquisition
tool, ``measure_afm_tile``, replays recorded AFM data tile by tile and needs the user's approval for each call. The
hidden AFM values of a request are never returned except for tiles that were measured.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from functools import cache, lru_cache

import numpy as np
import pandas as pd

from .. import planner, queries
from ..data import PROCESSED, RESULTS

SAMPLES = ("brass", "polymer", "wire")
CHANNELS = {
    "brass": ("SE", "BSD sum", "BSD x-slope", "BSD y-slope"),
    "polymer": ("SE 7.5 kV", "BSD sum", "BSD x-slope", "BSD y-slope"),
    "wire": ("SE",),
}
LABELS = ("composition", "relief", "both", "unexplained", "missing evidence", "any")
DESCRIPTION = {
    "brass": "two-phase Cu-Zn brass (alpha Cu-rich, beta Zn-rich), polished; SE, four-quadrant BSD, EDS spectrum "
    "image, AFM",
    "polymer": "phase-separated PS/LDPE blend spin-cast on silicon; SE at 7.5 and 15 kV, BSD, EDS (sees only the Si "
    "substrate), AFM and FIRE mechanical maps",
    "wire": "Nb3Sn superconducting wire cross-section; SE, EDS (Cu, Nb, Sn maps), AFM over a 20 um field; no BSD",
}
REQUESTS = {"brass": queries.brass_request, "polymer": queries.polymer_request, "wire": queries.wire_request}
EDS_SPOT_S = 20.0


def _round(value, digits: int = 3):
    """JSON-ready copy with floats rounded and non-finite values as None."""
    if isinstance(value, (float, np.floating)):
        return round(float(value), digits) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, dict):
        return {k: _round(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round(v, digits) for v in value]
    return value


@cache
def _result(name: str):
    path = RESULTS / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"results/{name}.json is missing; run the script that writes it (see README)")
    return json.loads(path.read_text())


@lru_cache(maxsize=1)
def _features() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "contrast_features.csv")


def _sample(sample: str) -> None:
    if sample not in SAMPLES:
        raise ValueError(f"unknown sample '{sample}'; choose one of {SAMPLES}")


def _channel(sample: str, channel: str) -> None:
    _sample(sample)
    if channel not in CHANNELS[sample]:
        raise ValueError(f"channel '{channel}' does not exist for {sample}; available: {list(CHANNELS[sample])}")


@dataclass
class Lab:
    """Session state: request universes, active plans with their measured tiles, and instrument time spent."""

    universes: dict = field(default_factory=dict)
    plans: dict = field(default_factory=dict)
    instrument_s: float = 0.0

    def universe(self, sample: str):
        if sample not in self.universes:
            self.universes[sample] = REQUESTS[sample]()
        return self.universes[sample]


def describe_capabilities(lab: Lab) -> dict:
    contrast = _result("contrast")["channels"]
    geometry = _result("geometry")
    requests = _result("recommend")["requests"]
    out = {}
    for sample in SAMPLES:
        channels = [
            {"channel": c["channel"], "shipping_instrument": not c["channel"].startswith("BSD"), "cv_r2": c["cv_r2"]}
            for c in contrast
            if c["sample"] == sample
        ]
        entry = {"sample": DESCRIPTION[sample], "electron_channels": channels, "measurement_request": requests[sample]}
        if sample in ("brass", "polymer"):
            mean = geometry[sample]["mean"]
            entry["bsd_height_accuracy"] = {
                "shape_r_ours": mean["stacked_shape_r"],
                "shape_r_quantum_design_sfs": mean["sfs_abs_shape_r"],
                "absolute_rmse_nm_ours_anchored": mean["fused_abs_rmse_nm"],
                "absolute_rmse_nm_quantum_design_sfs": mean["sfs_abs_abs_rmse_nm"],
            }
        out[sample] = entry
    out["notes"] = [
        "SE, EDS and AFM are on the shipping instrument; the four-quadrant BSD is experimental.",
        "measure_afm_tile replays recorded AFM data tile by tile; the user approves each tile.",
        "Polymer EDS sees only the silicon substrate; FIRE stiffness and adhesion identify the polymer phases.",
    ]
    return _round(out)


def check_data_trust(lab: Lab, sample: str) -> dict:
    _sample(sample)
    report = next(r for r in _result("checks") if r["sample"] == sample)
    alignments = [
        {
            "pair": r["pair"],
            "offset_um": r["offset_um"],
            "sigma_um": r["sigma_um"],
            "trust": r["trust"],
            "similarity_used": bool((r.get("similarity") or {}).get("preferred")),
        }
        for r in _result("registration")[sample]
    ]
    flags = [
        {"severity": c["severity"], "id": c["id"], "message": c["message"]}
        for c in report["checks"]
        if c["severity"] in ("error", "warn")
    ]
    return _round({"sample": sample, "alignments": alignments, "flags": flags[:25], "summary": report.get("summary")})


def audit_element_maps(lab: Lab, sample: str) -> dict:
    _sample(sample)
    audit = _result("eds_audit")[sample]
    rows = []
    for r in audit["rows"]:
        rows.append(
            {
                "element": r["element"],
                "verdict": r.get("verdict"),
                "main_line_kev": r.get("main_line_kev"),
                "z_after_artifacts": r.get("z_after_artifacts"),
                "z_confirm": r.get("z_confirm"),
            }
        )
    supported = [r["element"] for r in rows if str(r["verdict"]).startswith("real")]
    out = {
        "sample": sample,
        "supported": supported,
        "unsupported": [r["element"] for r in rows if r["element"] not in supported],
        "maps": rows,
        "method": "escape and pile-up peaks of the matrix lines removed at their predicted sizes; nested "
        "likelihood-ratio "
        "fit per element with a fixed detector line shape; a confirming line where one should be visible",
        "validation": "on 379 held-out certified NIST and BAM spectra the audit accepted 7.3% of impostor elements "
        "against 52% for an unchecked peak identification, at the same recall (95.5%)",
        "advice": "Do not report an element from a map listed as unsupported.",
    }
    if sample == "wire":
        ta = _result("ta_escape")
        out["tantalum"] = {
            "free_fit_ta_m_over_sn_l": ta["free_fit"]["ta_m_over_sn_l"],
            "predicted_sn_l_escape_fraction": ta["reed_ware_escape_fraction"]["Sn L-alpha 3.444 keV"],
            "ta_m_counts_at_predicted_escape": ta["at_predicted_escape"]["ta_m_counts"],
            "verdict": "no tantalum: the 'Ta M-alpha' peak is the Si-escape peak of Sn L-alpha, and no Ta L lines "
            "appear",
        }
    return _round(out)


def explain_contrast(lab: Lab, sample: str, channel: str, label: str = "any", max_features: int = 8) -> dict:
    _channel(sample, channel)
    if label not in LABELS:
        raise ValueError(f"label must be one of {LABELS}")
    summary = next(c for c in _result("contrast")["channels"] if c["sample"] == sample and c["channel"] == channel)
    f = _features()
    f = f[(f["sample"] == sample) & (f["channel"] == channel)]
    chosen = f if label == "any" else f[f["label"] == label]
    chosen = chosen.sort_values("peak_z", ascending=False).head(max(1, min(int(max_features), 25)))
    features = [
        {
            "id": int(r.id),
            "label": r.label,
            "p_label": r.p_label,
            "x_um": r.x_um,
            "y_um": r.y_um,
            "area_um2": r.area_um2,
            "polarity": r.polarity,
            "composition_share": r.composition_share,
            "relief_share": r.relief_share,
        }
        for r in chosen.itertuples()
    ]
    return _round(
        {
            "sample": sample,
            "channel": channel,
            "feature_label_counts": summary["label_counts"],
            "mean_label_probability": summary["mean_p_label"],
            "what_drives_this_channel": summary["evidence_weights"],
            "out_of_sample_r2": summary["cv_r2"],
            "features": features,
            "method": "additive cause model (material, relief slope, relief shape, material x relief) at 0.25 um; "
            "label "
            "probabilities over registration-posterior and block-bootstrap draws; 94% accurate on synthetic scenes",
        }
    )


def get_feature(lab: Lab, sample: str, channel: str, feature_id: int) -> dict:
    _channel(sample, channel)
    f = _features()
    row = f[(f["sample"] == sample) & (f["channel"] == channel) & (f["id"] == int(feature_id))]
    if row.empty:
        raise ValueError(f"no feature {feature_id} in {sample} / {channel}")
    out = row.iloc[0].to_dict()
    out["label_probabilities"] = {k[2:]: out.pop(k) for k in list(out) if k.startswith("p_") and k != "p_label"}
    return _round(out)


def estimate_height(lab: Lab, sample: str, x_um: float | None = None, y_um: float | None = None) -> dict:
    _sample(sample)
    if sample == "wire":
        return {
            "sample": sample,
            "available": False,
            "reason": "the wire has no BSD data; height exists only where AFM scanned",
        }
    geometry = _result("geometry")[sample]
    mean = geometry["mean"]
    out = {
        "sample": sample,
        "available": True,
        "accuracy_vs_afm": {
            "shape_r_ours": mean["stacked_shape_r"],
            "shape_r_quantum_design_sfs": mean["sfs_abs_shape_r"],
            "afm_noise_ceiling_r": mean["ceiling_r"],
            "absolute_rmse_nm_ours_anchored": mean["fused_abs_rmse_nm"],
            "absolute_rmse_nm_quantum_design_sfs": mean["sfs_abs_abs_rmse_nm"],
        },
        "error_by_distance_from_afm": geometry["error_by_distance"],
        "interval_coverage": geometry["coverage"],
    }
    if x_um is not None and y_um is not None:
        with np.load(PROCESSED / f"height_{sample}.npz") as m:
            extent, pixel = m["extent"], float(m["pixel_um"])
            col, row = int(round((x_um - extent[0]) / pixel)), int(round((y_um - extent[2]) / pixel))
            if not (0 <= row < m["height_um"].shape[0] and 0 <= col < m["height_um"].shape[1]):
                out["at_position"] = {"inside_bsd_field": False, "field_um": list(extent)}
            else:
                out["at_position"] = {
                    "inside_bsd_field": True,
                    "height_nm": float(m["height_um"][row, col]) * 1e3,
                    "halfwidth95_nm": float(m["halfwidth_nm"][row, col]),
                    "afm_measured_here": bool(m["afm_measured"][row, col]),
                    "distance_to_afm_um": float(m["distance_um"][row, col]),
                    "outside_training_range": bool(m["novel"][row, col]),
                }
    return _round(out)


def physics_facts(lab: Lab, sample: str) -> dict:
    _sample(sample)
    g = _result("geometry")
    names = {
        "brass": ("alpha brass", "beta brass"),
        "polymer": ("polystyrene", "polyethylene", "Si"),
        "wire": ("Nb3Sn", "Cu"),
    }
    materials = [m for m in g["materials"] if m["material"].startswith(names[sample])]
    out = {"sample": sample, "materials": materials}
    if sample == "brass":
        out["phase_contrast_in_bsd"] = g["yield_contrast"]["alpha vs beta brass"]
        out["checks"] = [
            "alpha and beta brass differ by 0.35% in backscatter yield, so the phase is nearly invisible in BSD per "
            "pixel; "
            "EDS separates them",
            "the slope constant k matches the nominal value of the detector geometry: a bulk metal behaves like the "
            "geometric model",
        ]
    elif sample == "polymer":
        mc = g["monte_carlo_thin_film"]
        out["phase_contrast_in_bsd"] = g["yield_contrast"]["polyethylene vs polystyrene"]
        out["thin_film"] = {
            "measured_k_ratio_polymer_over_brass": mc["measured_k_ratio_polymer_over_brass"],
            "monte_carlo_peak_k_ratio": mc["peak_k_ratio"],
            "monte_carlo_peak_thickness_nm": mc["peak_thickness_nm"],
            "interpretation": "a thin PS/LDPE film on silicon, roughly 50-250 nm, most consistent with about 100 nm: "
            "most "
            "detected electrons come from the Si and carry slope only through the film, so k is about 4x the brass "
            "value",
        }
        out["film_thickness_from_bsd_brightness"] = g["thickness"]
        out["soft_domains_bsd_vs_afm"] = g["domain_protrusion"]["summary"]
        out["fire_load_nn"] = g["fire_load"]
    else:
        out["checks"] = [
            "no BSD on the wire: relief must come from AFM; SE mixes composition and relief",
            "Nb3Sn is much harder than annealed Cu, so polishing leaves the Nb-rich bundles standing proud",
        ]
        relief = _result("link")["wire_bundle_relief"]
        out["bundle_relief_vs_cu"] = {
            "measured_nm": relief["our registration"]["difference_nm"],
            "ci95_nm_over_registration_draws": relief["our registration"]["ci95_nm"],
            "r_height_vs_nb_minus_cu": relief["our registration"]["r"],
            "with_package_coordinates_nm": relief["package coordinates"]["difference_nm"],
            "method": "AFM height (plane removed) where EDS Nb exceeds Cu, minus the rest, after registration",
        }
        out["tantalum"] = audit_element_maps(lab, "wire")["tantalum"]
    return _round(out)


def start_measurement_plan(lab: Lab, sample: str, k: int = 5) -> dict:
    _sample(sample)
    k = int(np.clip(k, 1, 15))
    universe = lab.universe(sample)
    lab.plans[sample] = {"k": k, "measured": {}, "universe": universe}
    nxt, _, _ = planner.recommend(universe, {}, k=k)
    candidates = universe.candidates
    return _round(
        {
            "sample": sample,
            "request": universe.request,
            "hidden_value": universe.target,
            "k": k,
            "candidate_tiles": len(candidates),
            "afm_seconds_per_tile": universe.cost_s,
            "cost_basis": universe.cost_note,
            "exhaustive_minutes": len(candidates) * universe.cost_s / 60,
            "first_tiles": [
                {
                    "tile_id": int(r.id),
                    "x_um": r.x_um,
                    "y_um": r.y_um,
                    "why": "space-filling start (fixes the value scale)",
                }
                for r in nxt.itertuples()
            ],
            "how_it_works": "Gaussian process over tiles: linear in cheap SE, BSD and EDS tile features plus a spatial "
            "residual; next tile = highest probability of beating the current k-th best per second; stops when the "
            "expected number of missed top-k tiles is below 0.2 and the model's leave-one-out skill is at least 0.4",
        }
    )


def _plan(lab: Lab, sample: str) -> dict:
    _sample(sample)
    if sample not in lab.plans:
        raise ValueError("no plan for this sample yet: call start_measurement_plan or find_features first")
    return lab.plans[sample]


def measure_afm_tile(lab: Lab, sample: str, tile_id: int) -> dict:
    plan = _plan(lab, sample)
    candidates = plan["universe"].candidates
    hit = candidates.index[candidates["id"] == int(tile_id)]
    if len(hit) == 0:
        raise ValueError(f"tile {tile_id} is not a candidate of the active plan")
    i = int(hit[0])
    if i in plan["measured"]:
        return _round({"tile_id": int(tile_id), "already_measured": True, "value": plan["measured"][i]})
    value = float(candidates["truth"].iloc[i])
    cost = float(plan["universe"].costs()[i])
    plan["measured"][i] = value
    lab.instrument_s += cost
    return _round(
        {
            "tile_id": int(tile_id),
            "x_um": candidates["x_um"].iloc[i],
            "y_um": candidates["y_um"].iloc[i],
            "measured": {"value": value, "quantity": plan["universe"].target},
            "instrument_seconds": cost,
            "session_instrument_minutes": lab.instrument_s / 60,
            "tiles_measured": len(plan["measured"]),
            "source": "replay of recorded AFM data",
        }
    )


def planner_status(lab: Lab, sample: str) -> dict:
    plan = _plan(lab, sample)
    universe = plan["universe"]
    nxt, answer, status = planner.recommend(universe, plan["measured"], k=plan["k"] or 5, n_next=5)
    out = {
        "sample": sample,
        "request": universe.request,
        "goal": universe.goal,
        "stop": bool(status["stop"]),
        "model_skill_loo": status.get("model_skill"),
        "note": status.get("note") or "",
        "measured_so_far": status["measured"],
        "minutes_spent": status["minutes_spent"],
        "next_candidates": nxt.rename(columns={"id": "tile_id"}).to_dict("records"),
    }
    if universe.goal == "threshold":
        out.update(
            threshold=status["threshold"],
            ambiguous=status["ambiguous"],
            above_measured=status["above_measured"],
            answer=answer.rename(columns={"id": "tile_id"}).to_dict("records"),
            rule="a candidate is reported above the threshold only once measured",
        )
    else:
        out.update(
            k=plan["k"],
            expected_missed_topk=status.get("expected_misses"),
            current_answer=answer.rename(columns={"id": "tile_id"}).to_dict("records"),
        )
    return _round(out)


def find_features(
    lab: Lab,
    sample: str,
    material: str = "any",
    min_area_um2: float | None = None,
    max_area_um2: float | None = None,
    property: str = "height_above_surroundings",
    goal: str = "top_k",
    k: int | None = 5,
    threshold_nm: float | None = None,
    polarity: str = "any",
) -> dict:
    _sample(sample)
    query = queries.FeatureQuery(
        sample, material, min_area_um2, max_area_um2, property, goal, k, threshold_nm, polarity
    )
    universe, matches = queries.compile_query(query)
    top = matches.sort_values(universe.proxy_col, ascending=False).head(10)
    out = {
        "request": query.describe(),
        "matching_features": len(matches),
        "with_recorded_afm_for_replay": len(universe.candidates),
        "top_by_cheap_evidence": [
            {
                "feature_id": int(r["id"]),
                "x_um": r["x_um"],
                "y_um": r["y_um"],
                "area_um2": r["area_um2"],
                "bsd_height_estimate_nm": r.get("bsd_height_contrast_nm"),
                "recorded_afm_available": bool(np.isfinite(r["truth"])),
            }
            for r in top.to_dict("records")
        ],
        "note": "matching uses cheap evidence only (composition maps, size, polarity); heights need AFM",
    }
    if goal == "list" or len(universe.candidates) < 3:
        return _round(out)
    lab.plans[sample] = {
        "k": k if goal == "top_k" else None,
        "measured": {},
        "universe": universe,
        "query": asdict(query),
    }
    nxt, _, _ = planner.recommend(universe, {}, k=k or 5)
    out["plan_started"] = True
    out["first_candidates"] = [
        {"tile_id": int(r.id), "x_um": r.x_um, "y_um": r.y_um, "action": r.action, "minutes": r.minutes}
        for r in nxt.itertuples()
    ]
    return _round(out)


def plan_instruments(lab: Lab, sample: str, survey_dose_percent: float = 2.0, k: int = 5, n_steps: int = 12) -> dict:
    _sample(sample)
    if sample != "brass":
        return {
            "supported": False,
            "reason": "instrument choice is implemented for the brass request, where composition (EDS) and roughness "
            "(AFM) are separate unknowns",
        }
    dose = float(np.clip(survey_dose_percent, 0.5, 100.0)) / 100
    k = int(np.clip(k, 1, 10))
    problem = queries.brass_survey_problem(dose=dose, seed=0)
    session = planner.InstrumentPlanner(problem, k=k)
    names = {"eds": "EDS spot", "afm": "AFM tile", "zoom": "higher-resolution scan"}
    steps = []
    for _ in range(int(np.clip(n_steps, 1, 40))):
        action, i = session.next_action("voi")
        if action is None:
            break
        session.apply(action, i)
        t = problem.tiles.iloc[i]
        steps.append(
            {
                "action": names[action],
                "tile_id": int(t.id),
                "x_um": t.x_um,
                "y_um": t.y_um,
                "cumulative_minutes": session.minutes,
            }
        )
    run = planner.run_instrument_policy(problem, "voi", k=k)
    replay = [r for r in _result("recommend")["instrument_replay"] if np.isclose(r["dose"], dose)]
    return _round(
        {
            "request": "Cu-rich regions with notable surface relief; where to measure roughness",
            "survey_dose_percent": dose * 100,
            "rule": "each step takes the action (EDS spot: is the tile Cu-rich? AFM tile: how rough? higher-resolution "
            "scan: sharper features) with the largest expected drop in answer uncertainty per second; stop when the "
            "expected number of misclassified tiles is below 0.3 and the roughness model is skilful",
            "first_steps": steps,
            "candidate_table": session.candidate_table(n=8).to_dict("records"),
            "this_run": {
                k_: run.get(k_)
                for k_ in ("stop_minutes", "stop_n_afm", "stop_n_eds", "stop_n_zoom", "stop_hits", "stop_value_ratio")
            },
            "replay_evidence_10_seeds": replay,
            "note": "replays recorded data: composition truth is the full-dose EDS map, roughness is the AFM",
        }
    )


def _object(properties: dict, required=None) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": list(required if required is not None else properties),
        "additionalProperties": False,
    }


SAMPLE = {"type": "string", "enum": list(SAMPLES), "description": "which sample"}
CHANNEL = {
    "type": "string",
    "enum": sorted({c for v in CHANNELS.values() for c in v}),
    "description": "electron-image channel (brass and wire: 'SE'; polymer: 'SE 7.5 kV'; BSD channels: brass and "
    "polymer only)",
}
NULLABLE_NUMBER = {"type": ["number", "null"]}

TOOLS = {
    "describe_capabilities": {
        "fn": describe_capabilities,
        "approval": False,
        "schema": {
            "description": "What each sample offers: electron channels, the measurement request the planner supports, "
            "its "
            "AFM cost, and BSD-height accuracy. Call first when a request does not clearly map to a sample and "
            "channel.",
            "input_schema": _object({}),
        },
    },
    "check_data_trust": {
        "fn": check_data_trust,
        "approval": False,
        "schema": {
            "description": "Alignment between channels (with uncertainty) and automatic data checks for a sample. "
            "Call before "
            "a claim that combines channels, or when asked how reliable the data are.",
            "input_schema": _object({"sample": SAMPLE}),
        },
    },
    "audit_element_maps": {
        "fn": audit_element_maps,
        "approval": False,
        "schema": {
            "description": "Which shipped EDS element maps the sample's own spectrum supports and which show elements "
            "that "
            "are not there. Call before reporting any element from an EDS map.",
            "input_schema": _object({"sample": SAMPLE}),
        },
    },
    "explain_contrast": {
        "fn": explain_contrast,
        "approval": False,
        "schema": {
            "description": "Why features in an SE or BSD image are bright or dark: composition, relief, both or "
            "unexplained, "
            "with probabilities and the channels that carry the evidence.",
            "input_schema": _object(
                {
                    "sample": SAMPLE,
                    "channel": CHANNEL,
                    "label": {"type": "string", "enum": list(LABELS)},
                    "max_features": {"type": "integer", "description": "1-25, most salient first"},
                }
            ),
        },
    },
    "get_feature": {
        "fn": get_feature,
        "approval": False,
        "schema": {
            "description": "Full evidence for one feature returned by explain_contrast.",
            "input_schema": _object({"sample": SAMPLE, "channel": CHANNEL, "feature_id": {"type": "integer"}}),
        },
    },
    "estimate_height": {
        "fn": estimate_height,
        "approval": False,
        "schema": {
            "description": "Surface height from the BSD detector anchored to AFM: accuracy against AFM and, at a stage "
            "position, the height with its 95% interval.",
            "input_schema": _object({"sample": SAMPLE, "x_um": NULLABLE_NUMBER, "y_um": NULLABLE_NUMBER}),
        },
    },
    "physics_facts": {
        "fn": physics_facts,
        "approval": False,
        "schema": {
            "description": "Physics behind a sample's signals: backscatter yields and contrasts, the BSD slope "
            "constant and the "
            "thin-film explanation on the polymer, AFM compression of soft domains, the tantalum verdict on the wire.",
            "input_schema": _object({"sample": SAMPLE}),
        },
    },
    "start_measurement_plan": {
        "fn": start_measurement_plan,
        "approval": False,
        "schema": {
            "description": "Start a plan for the sample's request (brass: roughest Cu-rich regions; polymer: most "
            "protruding "
            "soft domains; wire: bundles standing most proud). Returns candidates, AFM cost and the first tiles.",
            "input_schema": _object(
                {"sample": SAMPLE, "k": {"type": "integer", "description": "top regions wanted (1-15)"}}
            ),
        },
    },
    "measure_afm_tile": {
        "fn": measure_afm_tile,
        "approval": True,
        "schema": {
            "description": "Acquire AFM over one candidate of the active plan (replays recorded AFM; costs instrument "
            "time; the "
            "user must approve). Measure what planner_status ranks first.",
            "input_schema": _object({"sample": SAMPLE, "tile_id": {"type": "integer"}}),
        },
    },
    "planner_status": {
        "fn": planner_status,
        "approval": False,
        "schema": {
            "description": "After measurements: next candidates with predicted values and intervals, the current "
            "answer, "
            "whether to stop, and the model's own skill.",
            "input_schema": _object({"sample": SAMPLE}),
        },
    },
    "find_features": {
        "fn": find_features,
        "approval": False,
        "schema": {
            "description": "Open-ended feature search by material, size, polarity and height relative to the "
            "surroundings. Use goal 'threshold' with threshold_nm for requests such as 'LDPE domains larger than "
            "1 um^2 that stand more than 30 nm proud' (only measured features are reported above the threshold); "
            "goal 'top_k' with k for 'the k tallest'; goal 'list' to list without measuring. For top_k and "
            "threshold it starts an AFM plan over the matching features: then measure with measure_afm_tile and "
            "check planner_status.",
            "input_schema": _object(
                {
                    "sample": SAMPLE,
                    "material": {
                        "type": "string",
                        "enum": ["any", "Cu-rich", "Zn-rich", "LDPE", "PS", "Nb-rich", "Cu-matrix"],
                    },
                    "min_area_um2": NULLABLE_NUMBER,
                    "max_area_um2": NULLABLE_NUMBER,
                    "property": {
                        "type": "string",
                        "enum": ["height_above_surroundings", "depth_below_surroundings", "relief_magnitude"],
                    },
                    "goal": {"type": "string", "enum": ["top_k", "threshold", "list"]},
                    "k": {"type": ["integer", "null"]},
                    "threshold_nm": NULLABLE_NUMBER,
                    "polarity": {"type": "string", "enum": ["any", "bright", "dark"]},
                }
            ),
        },
    },
    "plan_instruments": {
        "fn": plan_instruments,
        "approval": False,
        "schema": {
            "description": "Which instrument to use next, not only where: for the brass request, choose per step "
            "between an "
            "EDS spot, an AFM tile and a higher-resolution scan by expected information per second.",
            "input_schema": _object(
                {
                    "sample": SAMPLE,
                    "survey_dose_percent": {"type": "number", "description": "survey EDS dose, % of a full map"},
                    "k": {"type": "integer"},
                    "n_steps": {"type": "integer", "description": "1-40"},
                }
            ),
        },
    },
}


def tool_specs() -> list[dict]:
    """Tool definitions for the Messages API, in a fixed order (stable prompt caching)."""
    return [{"name": name, "strict": True, **tool["schema"]} for name, tool in TOOLS.items()]


def call_tool(lab: Lab, name: str, arguments: dict) -> dict:
    """Run one tool by name with Claude's arguments."""
    if name not in TOOLS:
        raise ValueError(f"unknown tool {name}")
    return TOOLS[name]["fn"](lab, **arguments)
