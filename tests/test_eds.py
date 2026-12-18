"""EDS line physics, the element-map audit on synthetic spectra, and the certified-spectra benchmark's bookkeeping."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from clear_microscopy import eds

ROOT = Path(__file__).resolve().parents[1]


def _benchmark():
    spec = importlib.util.spec_from_file_location("eds_certified", ROOT / "benchmarks" / "eds_certified.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _spectrum(peaks, beam_kv=15.0, background=200.0, seed=0, step_kev=0.01):
    """Synthetic SDD spectrum: element families at given counts in their weight-1 line on a smooth background."""
    e = np.arange(0.1, beam_kv, step_kev)
    mean = background * (1 + 0.5 * np.exp(-e / 3))
    for element, n in peaks:
        for line_kev, w in eds.line_family(element, beam_kv)[1]:
            sigma = float(eds._fwhm_kev(line_kev)) / 2.3548
            mean = mean + n * w * np.exp(-0.5 * ((e - line_kev) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi)) * step_kev
    return e, np.random.default_rng(seed).poisson(mean).astype(float)


def _add_line(e, spectrum, line_kev, n, seed=1, step_kev=0.01):
    sigma = float(eds._fwhm_kev(line_kev)) / 2.3548
    shape = np.exp(-0.5 * ((e - line_kev) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi)) * step_kev
    return spectrum + np.random.default_rng(seed).poisson(n * shape)


def test_escape_fraction_and_excitation_rule():
    assert 0.008 < float(eds.si_escape_fraction(3.444)) < 0.011  # Sn L-alpha: about 0.9%
    assert float(eds.si_escape_fraction(1.5)) == 0.0  # below the Si K edge
    assert eds.line_family("Ca", 5.0)[0] == "K"  # Ca K-alpha 3.69 keV is excited at 5 kV
    assert eds.line_family("Fe", 5.0)[0] == "L"  # Fe K needs 7.1 keV
    assert eds.line_family("Ta", 15.0)[0] == "L"


def test_audit_accepts_a_real_minor_element_and_rejects_an_overlap_impostor():
    e, spectrum = _spectrum([("Fe", 2e6), ("Cr", 2e5)])
    rows, _ = eds.audit_maps(spectrum.reshape(1, 1, -1), e, ["Cr", "Mn"], ["Fe"], live_time_s=100.0)
    verdicts = {r["element"]: r["verdict"] for r in rows}
    assert verdicts["Cr"] == "real"
    assert verdicts["Mn"] != "real"


def test_audit_rejects_a_sum_peak_impostor_but_accepts_a_real_element_on_the_sum_position():
    # The Al K-alpha self-sum at 2.97 keV falls on Ag L-alpha (2.98 keV); the data carry a sum peak three times the
    # 100 ns prediction, within the fitted allowance, so absent Ag must not be accepted while real Ag is.
    n_al, live_time_s = 5e6, 100.0
    predicted = 0.5 * n_al * 2 * eds.PILEUP_RESOLVING_S * n_al / live_time_s
    e, spectrum = _spectrum([("Al", n_al)], beam_kv=10.0)
    spectrum = _add_line(e, spectrum, 2 * 1.4865, 3 * predicted)
    rows, _ = eds.audit_maps(spectrum.reshape(1, 1, -1), e, ["Ag"], ["Al"], live_time_s=live_time_s, beam_kv=10.0)
    assert rows[0]["verdict"] != "real"
    e2, spectrum2 = _spectrum([("Al", n_al), ("Ag", 40 * predicted)], beam_kv=10.0)
    spectrum2 = _add_line(e2, spectrum2, 2 * 1.4865, 3 * predicted)
    rows2, _ = eds.audit_maps(spectrum2.reshape(1, 1, -1), e2, ["Ag"], ["Al"], live_time_s=live_time_s, beam_kv=10.0)
    assert rows2[0]["verdict"] == "real"


def test_fit_window_recovers_line_counts():
    e, spectrum = _spectrum([("Cu", 1e5)], background=50.0)
    lines = eds.line_family("Cu", 15.0)[1]
    fit = eds.fit_window(e * 1000, spectrum, {"Cu": lines}, (7.6, 9.3))
    assert fit["amp"]["Cu"] == pytest.approx(1e5, rel=0.03)


def test_two_phase_posterior_separates_a_synthetic_mixture():
    rng = np.random.default_rng(0)
    values = np.r_[rng.normal(0.28, 0.01, 4000), rng.normal(0.36, 0.01, 2000), [np.nan]]
    posterior, (means, _, weights) = eds.two_phase_posterior(values)
    assert means == pytest.approx([0.28, 0.36], abs=0.002) and weights[0] == pytest.approx(2 / 3, abs=0.02)
    assert np.isnan(posterior[-1]) and posterior[0] > 0.99 and posterior[4500] < 0.01


def test_benchmark_truth_parsing_and_exclusions(tmp_path):
    b = _benchmark()
    assert b.parse_formula("CaMgC2O6") == ["C", "Ca", "Mg", "O"]
    assert b.parse_formula("Arsenopyrite") is None and b.parse_formula("SP28") is not None  # hence NOT_A_FORMULA
    assert b.truth("x/Arsenopyrite_FeAsS_Sp28_5keV/a.msa", {})[0] == ["As", "Fe", "S"]
    assert b.truth("x/Albite_SP28_5keV/a.msa", {})[0] == ["Al", "Na", "O", "Si"]
    assert b.truth("x/Anhydrite_CaSO4_5keV/SP28 Andradite3.msa", {})[0] is None
    assert b.truth("x/NIST-SRM482_AuCu-alloys_5keV/a.msa", {})[0] is None
    assert b.truth("y/z.msa", {"D2STDCMP": "GaP,(P:30.76),(Ga:69.24),5.0"}) == (["Ga", "P"], "header")
    assert b.stated_kv("a/Fe2O3_5keV/Fe2O3_4_HiTc_5kV40nAMed5eV82kHz6DT_100s.msa") == 5.0
    assert b.stated_kv("a/AlN_5keV/AlN_example/AlN_10keV.msa") == 10.0
    assert b.stated_kv("Standards/GaP std.msa") is None
    path = tmp_path / "s.msa"
    path.write_text(
        "#FORMAT : EMSA\n#XUNITS : eV\n#XPERCHAN : 10\n#OFFSET : -100\n#BEAMKV : 5\n#SPECTRUM :\n1, 2, 3\n4\n"
    )
    energy, counts, meta = b.read_msa(path)
    assert list(counts) == [1, 2, 3, 4] and energy[0] == pytest.approx(-0.1) and meta["BEAMKV"] == "5"


def test_benchmark_impostors_are_deterministic_and_exclude_the_truth():
    b = _benchmark()
    certified = ["Pb", "S"]
    first = b.impostors(certified, 5.0, b.main_line_kev("S", 5.0), "seed")
    assert first == b.impostors(certified, 5.0, b.main_line_kev("S", 5.0), "seed")
    chosen = set(first[0] + first[1] + first[2])
    assert not chosen & set(certified) and not chosen & b.NOT_IMPOSTOR
    assert "Mo" in first[0]  # Mo L-alpha on S K-alpha and Pb M-alpha
    p, lo, hi = b._proportion(95, 100)
    assert lo < p < hi <= 1
