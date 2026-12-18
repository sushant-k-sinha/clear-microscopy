import numpy as np
import pytest

from clear_microscopy import bsd, physics
from clear_microscopy.data import sample_dir

needs_data = pytest.mark.skipif(not sample_dir("polymer").exists(), reason="challenge package not in data/challenge")


def test_backscatter_contrast_of_the_phases():
    brass = physics.yield_contrast("alpha brass (Cu-30Zn)", "beta brass (Cu-45Zn)")
    polymer = physics.yield_contrast("polyethylene (CH2)n", "polystyrene (C8H8)")
    assert brass == pytest.approx(0.0035, abs=0.0003)
    assert polymer == pytest.approx(0.084, abs=0.003)


def test_reuter_eta_of_copper():
    assert physics.reuter_eta(29) == pytest.approx(0.302, abs=0.002)


def test_hertz_and_sneddon_indentation():
    # Sphere, R = 10 nm, F = 10 nN: soft LDPE (0.2 GPa) indents about 4.5 nm, stiff PS (2 GPa) about 1 nm
    assert physics.hertz_indentation_nm(0.2, 10, 10, poisson=0.45) == pytest.approx(4.476, abs=0.01)
    assert physics.hertz_indentation_nm(2.0, 10, 10, poisson=0.35) == pytest.approx(1.035, abs=0.01)
    # Cone: depth grows as sqrt(force)
    ratio = physics.sneddon_indentation_nm(0.1, 400, 35) / physics.sneddon_indentation_nm(0.1, 100, 35)
    assert ratio == pytest.approx(2.0)


def test_monte_carlo_table_peaks_near_100_nm():
    mc = physics.monte_carlo_thin_film()
    assert mc["peak_thickness_nm"] == 100.0
    assert mc["measured_k_ratio_polymer_over_brass"] == pytest.approx(4.36, abs=0.01)


def test_k_by_band_recovers_a_known_slope_constant():
    from scipy import ndimage

    rng = np.random.default_rng(0)
    z = ndimage.gaussian_filter(rng.normal(size=(160, 160)), 4) * 2.0
    gy_rows, gx = np.gradient(z, 0.1)
    k = 3.0
    sx, sy_up = -gx / k, gy_rows / k  # convention: dz/dx = -k Sx, dz/dy_up = -k Sy, rows point down
    quadrants = {"NW": 1 + sx + sy_up, "SE": 1 + sx - sy_up, "NE": 1 - sx - sy_up, "SW": 1 - sx + sy_up}
    stack = bsd.HeightStack("synthetic", 0.1, (0, 16, 0, 16), quadrants, None, z, z, z)
    rows = physics.k_by_band(stack, edges_um=(0.2, 0.4, 0.8))
    assert all(r["k"] == pytest.approx(k, rel=0.05) for r in rows)


@needs_data
def test_fire_load_from_metadata():
    load = physics.fire_load()
    assert load["setpoint_force_nn"] == pytest.approx(346.6, abs=0.5)
    assert load["adhesion_soft_nn"] < load["adhesion_stiff_nn"]
