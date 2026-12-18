"""Check-report logic on synthetic inputs, plus a smoke test on the real data when it is present."""

import json

import numpy as np
import pytest

from clear_microscopy import align, checks
from clear_microscopy.data import DATA

HAS_DATA = (DATA / "Brass").exists()


def gaussian_peak(energy_ev, center_kev, counts, fwhm_ev=120.0):
    sigma = fwhm_ev / 2.3548
    return counts * np.exp(-0.5 * ((energy_ev - center_kev * 1000) / sigma) ** 2)


def test_sum_peak_without_its_companion_is_flagged():
    energy_ev = np.arange(0.0, 10000.0, 10.0)
    spectrum = 50.0 + gaussian_peak(energy_ev, 1.740, 1e6) + gaussian_peak(energy_ev, 3.480, 5e3)
    found = checks.eds_spectrum_checks(spectrum, energy_ev, "test spectrum")
    flagged = [c for c in found if c.id == "EDS-SUM-PEAK" and c.severity == "warn"]
    assert flagged and "Sn La" in flagged[0].message


def test_alignment_checks_flag_drift_offsets_similarity_and_untrusted_pairs():
    control, afm, eds_pair = (p.name for p in align.PAIRS["brass"])
    similarity = {
        "t_um": [0, 0],
        "scale": 0.98,
        "rot_deg": -1.5,
        "pivot_um": [0, 0],
        "cov": np.diag([1e-4, 1e-4, 1e-5, 0.01]).tolist(),
        "preferred": True,
    }
    offsets = {
        control: {
            "offset_um": [0.5, 0.0],
            "sigma_um": [0.02, 0.02],
            "trust": "high",
            "similarity": None,
            "ncc_registered": 0.9,
        },
        afm: {
            "offset_um": [-10.8, 6.3],
            "sigma_um": [0.07, 0.06],
            "trust": "high",
            "similarity": similarity,
            "ncc_registered": 0.8,
        },
        eds_pair: {
            "offset_um": [1.5, 0.2],
            "sigma_um": [0.5, 0.5],
            "trust": "low",
            "similarity": None,
            "ncc_registered": 0.1,
        },
    }
    ids = {c.id for c in checks.alignment_checks("brass", offsets)}
    assert {"ALIGN-DRIFT", "ALIGN-OFFSET", "ALIGN-SIMILARITY", "ALIGN-UNTRUSTED"} <= ids


def test_element_map_audit_is_turned_into_checks(tmp_path):
    audit = {
        "polymer": {
            "rows": [
                {"element": "Si", "verdict": "real (matrix element)"},
                {"element": "Fe", "verdict": "not detected", "z_after_artifacts": 1.8},
            ]
        },
        "wire": {
            "rows": [
                {
                    "element": "Ta",
                    "verdict": "misidentified (confirming line absent)",
                    "z_after_artifacts": 13.6,
                    "z_confirm": 1.8,
                }
            ]
        },
    }
    path = tmp_path / "eds_audit.json"
    path.write_text(json.dumps(audit))
    polymer = checks.eds_map_checks("polymer", path)
    assert [c.target for c in polymer if c.severity == "warn"] == ["polymer EDS map Fe"]
    assert "1 of 2" in polymer[-1].message
    wire = checks.eds_map_checks("wire", path)
    assert "escape peak of Sn L-alpha" in wire[0].message and "Ta L-beta" in wire[0].message


def test_field_of_view_mismatch_is_an_error():
    result = {
        "moving": "AFM",
        "mismatch": True,
        "best": {"factor": 0.33, "fov_um": 20.0, "ncc": 0.4},
        "nominal": {"ncc": 0.05},
    }
    found = checks.field_of_view_checks([result])
    assert found[0].id == "FOV-MISMATCH" and found[0].severity == "error"


def test_markdown_summary_lists_alignment_and_warnings():
    report = {
        "sample": "brass",
        "summary": {"error": 0, "warn": 1, "info": 0},
        "alignment": [
            {
                "pair": "brass: AFM height -> BSD height",
                "offset_um": [-10.8, 6.3],
                "sigma_um": [0.07, 0.06],
                "trust": "high",
                "model": "similarity",
            }
        ],
        "field_of_view": [],
        "afm_quality": {},
        "checks": [
            {"id": "ALIGN-OFFSET", "severity": "warn", "target": "pair", "message": "off by 12.5 um", "evidence": {}}
        ],
    }
    text = checks.to_markdown([report])
    assert "(-10.80, +6.30)" in text and "ALIGN-OFFSET" in text


@pytest.mark.skipif(not HAS_DATA, reason="challenge package not in data/challenge")
def test_wire_report_flags_the_low_trust_60um_afm():
    report = checks.build_report("wire", with_field_of_view=False)
    targets = {c["target"] for c in report["checks"] if c["id"] == "ALIGN-UNTRUSTED"}
    assert "wire: 'AFM 60 um' (as labelled) -> SE 60 um" in targets
