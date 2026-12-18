"""Registration on synthetic textures with known transforms, and against the stored results when the data exist."""

import numpy as np
import pytest
from scipy import ndimage

from clear_microscopy import align
from clear_microscopy.data import DATA, resample

PIXEL_UM = 0.05
HAS_DATA = (DATA / "Brass").exists()


def world_texture(n=900, seed=0, sigma=3.0):
    rng = np.random.default_rng(seed)
    texture = ndimage.gaussian_filter(rng.standard_normal((n, n)), sigma)
    return texture / texture.std(), (0.0, (n - 1) * PIXEL_UM, 0.0, (n - 1) * PIXEL_UM)


def sample(world, world_extent, extent, shape, delta=(0.0, 0.0)):
    """A channel whose sidecar extent is ``extent`` and whose content is the world displaced by ``delta``: a feature
    at true position p appears at p + delta, so the expected offset is ``delta``."""
    shifted = (extent[0] - delta[0], extent[1] - delta[0], extent[2] - delta[1], extent[3] - delta[1])
    return resample(world, world_extent, shifted, shape)


def map_points(transform, points):
    t = np.asarray(transform["shift_um"], float)
    theta = np.deg2rad(transform["rot_deg"])
    c = np.asarray(transform["center"], float)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return c + t + transform["scale"] * (points - c) @ rotation.T


def test_masked_ncc_peak_has_the_documented_sign():
    rng = np.random.default_rng(1)
    f = ndimage.gaussian_filter(rng.standard_normal((80, 80)), 2)
    g = np.roll(np.roll(f, 5, axis=0), -3, axis=1)  # g(x) = f(x - d) with d = (5, -3)
    mask = np.ones_like(f, bool)
    ncc, _, uy, ux = align.masked_ncc(f, mask, g, mask, 10)
    i = np.unravel_index(np.nanargmax(ncc), ncc.shape)
    assert (uy[i[0]], ux[i[1]]) == (-5, 3)


def test_known_shift_is_recovered_inside_its_interval():
    world, world_extent = world_texture()
    fixed_extent, moving_extent, delta = (5.0, 25.0, 5.0, 25.0), (12.0, 32.0, 10.0, 30.0), (1.3, -0.7)
    fixed = sample(world, world_extent, fixed_extent, (401, 401))
    moving = sample(world, world_extent, moving_extent, (301, 301), delta)
    prep = align.Preprocess(highpass_um=2)
    result = align.register(
        fixed, fixed_extent, moving, moving_extent, search_um=4, coarse_px_um=0.2, fine_px_um=0.05,
        prep_fixed=prep, prep_moving=prep, fit_similarity=False,
    )  # fmt: skip
    error = np.abs(np.subtract(result["offset_um"], delta))
    assert np.all(error < 0.06)
    assert np.all(error <= 3 * np.asarray(result["sigma_um"]) + 0.03)
    assert result["trust"] == "high"


def test_similarity_fit_recovers_scale_and_rotation():
    world, world_extent = world_texture(seed=11, n=1100)
    fixed_extent, moving_extent = (5.0, 45.0, 5.0, 45.0), (12.0, 36.0, 12.0, 36.0)
    center, shift, scale, rot_deg = (24.0, 24.0), (0.7, -0.4), 1.03, 1.5
    fixed = sample(world, world_extent, fixed_extent, (801, 801))
    theta = np.deg2rad(-rot_deg)
    inverse = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    moving = resample(
        world, world_extent, moving_extent, (481, 481), shift_um=tuple(-(inverse @ np.asarray(shift)) / scale),
        scale=1 / scale, rot_deg=-rot_deg, center=center,
    )  # fmt: skip
    prep = align.Preprocess(highpass_um=2)
    result = align.register(
        fixed, fixed_extent, moving, moving_extent, search_um=4, coarse_px_um=0.2, fine_px_um=0.05,
        prep_fixed=prep, prep_moving=prep,
    )  # fmt: skip
    similarity = result["similarity"]
    assert similarity["preferred"]
    assert abs(similarity["scale"] - scale) < 0.004 and abs(similarity["rot_deg"] - rot_deg) < 0.2
    points = np.array([[15.0, 15.0], [33.0, 18.0], [20.0, 33.0], [30.0, 30.0]])
    fitted = {
        "shift_um": similarity["t_um"],
        "scale": similarity["scale"],
        "rot_deg": similarity["rot_deg"],
        "center": similarity["pivot_um"],
    }
    truth = {"shift_um": shift, "scale": scale, "rot_deg": rot_deg, "center": center}
    assert np.abs(map_points(fitted, points) - map_points(truth, points)).max() < 0.06


def test_field_of_view_check_detects_a_wrong_scan_size():
    world, world_extent = world_texture(seed=7, n=1400, sigma=4)
    fixed_extent = (5.0, 65.0, 5.0, 65.0)
    moving = sample(world, world_extent, (25.0, 45.0, 30.0, 50.0), (300, 300))  # a true 20 um field
    claimed = (5.0, 65.0, 10.0, 70.0)  # metadata claims 60 um about the same centre
    fixed = sample(world, world_extent, fixed_extent, (601, 601))
    prep = align.Preprocess(highpass_um=3)
    out = align.field_of_view_check(
        fixed, fixed_extent, moving, claimed, search_um=30, coarse_px_um=0.25, prep_fixed=prep, prep_moving=prep
    )
    assert abs(out["best"]["factor"] - 1 / 3) < 0.05 and out["mismatch"]


def test_identity_transform_round_trips():
    image = ndimage.gaussian_filter(np.random.default_rng(2).standard_normal((60, 80)), 2)
    extent = (0.0, 7.9, 0.0, 5.9)
    assert np.allclose(align.place(image, extent, extent, image.shape), image)


def test_posterior_draws_follow_the_stored_covariance():
    entry = {"offset_um": (1.0, -2.0), "cov_um2": [[0.01, 0.0], [0.0, 0.04]], "similarity": None}
    draws = np.array([t["shift_um"] for t in align.sample_transforms(entry, 4000, np.random.default_rng(0))])
    assert np.allclose(draws.mean(0), (1.0, -2.0), atol=0.01) and np.allclose(draws.std(0), (0.1, 0.2), atol=0.01)


@pytest.mark.skipif(not HAS_DATA, reason="challenge package not in data/challenge")
def test_brass_control_pair_matches_stored_result():
    pair = align.PAIRS["brass"][0]
    fixed, fixed_extent = pair.fixed.load("brass")
    moving, moving_extent = pair.moving.load("brass")
    result = align.register(
        fixed, fixed_extent, moving, moving_extent, search_um=pair.search_um, coarse_px_um=pair.coarse_px_um,
        fine_px_um=pair.fine_px_um, prep_fixed=pair.prep_fixed, prep_moving=pair.prep_moving,
    )  # fmt: skip
    stored = align.load_offsets("brass")[pair.name]
    assert np.allclose(result["offset_um"], stored["offset_um"], atol=0.02)
    assert result["trust"] == stored["trust"]
