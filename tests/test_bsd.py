import struct
import sys
import zlib

import numpy as np
import pytest

from clear_microscopy import bsd
from clear_microscopy.data import PROJECT, sample_dir

BENCHMARKS = PROJECT / "benchmarks"
needs_data = pytest.mark.skipif(not sample_dir("brass").exists(), reason="challenge package not in data/challenge")


def rough_surface(n=128, seed=0):
    rng = np.random.default_rng(seed)
    from scipy import ndimage

    return ndimage.gaussian_filter(rng.normal(size=(n, n)), 3) + 0.002 * np.add.outer(np.arange(n), np.arange(n))


def test_integration_recovers_a_rough_surface():
    z = rough_surface()
    gy, gx = np.gradient(z, 0.05)
    recovered = bsd.integrate(gx, gy, 0.05)
    assert np.corrcoef(recovered.ravel(), (z - z.mean()).ravel())[0, 1] > 0.999


def test_slope_signals_of_a_tilted_plane():
    # A facet tilted toward +x brightens the segments on the +x side (NW and SE in the detector's image layout)
    a = 0.05
    quadrants = {
        "NW": np.full((8, 8), 1 + a),
        "SE": np.full((8, 8), 1 + a),
        "NE": np.full((8, 8), 1 - a),
        "SW": np.full((8, 8), 1 - a),
    }
    sx, sy = bsd.slope_signals(quadrants)
    assert np.allclose(sx, a) and np.allclose(sy, 0) and np.allclose(bsd.saddle_signal(quadrants), 0)
    assert abs(bsd.K_NOMINAL - 2.66) < 0.01


def quadrants_from_signals(sx, sy):
    """Quadrant images whose normalised slope signals are exactly (sx, sy)."""
    return {"NW": 1 + sx + sy, "SE": 1 + sx - sy, "NE": 1 - sx - sy, "SW": 1 - sx + sy}


def test_quadrant_slope_height_scales_with_k():
    z = rough_surface(64)
    gy_rows, gx = np.gradient(z, 1.0)
    k = 2.0
    quadrants = quadrants_from_signals(-gx / k, gy_rows / k)  # dz/dx = -k Sx, rows point down
    sx, sy = bsd.slope_signals(quadrants)
    assert np.allclose(sx, -gx / k) and np.allclose(sy, gy_rows / k)
    h = bsd.quadrant_slope_height(quadrants, 1.0, k=k)
    # the mean of each slope signal is removed on purpose (quadrant gains are not balanced)
    expected = bsd.integrate(gx - gx.mean(), gy_rows - gy_rows.mean(), 1.0)
    assert np.allclose(h, expected - expected.min()) and h.min() == pytest.approx(0)
    assert np.corrcoef(h.ravel(), bsd.remove_plane(z).ravel())[0, 1] > 0.98


def test_shape_metrics_ignore_offset_and_plane():
    z = rough_surface(64)
    yy, xx = np.indices(z.shape)
    mask = np.ones(z.shape, bool)
    m = bsd.shape_metrics(z + 3 + 0.01 * xx - 0.02 * yy, z, mask)
    assert m["r"] == pytest.approx(1.0) and m["rmse_nm"] < 1e-6


def test_quadrant_folds_partition_the_measured_area():
    mask = np.zeros((40, 40), bool)
    mask[5:35, 5:35] = True
    folds = bsd.quadrant_folds(mask, margin_px=2)
    tests = sum(test.astype(int) for _, _, test in folds)
    assert np.array_equal(tests > 0, mask) and tests.max() == 1
    assert all(not (train & test).any() for _, train, test in folds)


def test_ridge_slopes_recover_a_linear_map():
    rng = np.random.default_rng(1)
    f = rng.normal(size=(50, 50, 3))
    gx, gy = 2 * f[..., 0] - f[..., 1], 0.5 * f[..., 2]
    px_, py_ = bsd.ridge_slopes(f, gx, gy, np.ones((50, 50), bool), alpha=1e-6)
    assert np.allclose(px_, gx, atol=1e-6) and np.allclose(py_, gy, atol=1e-6)


def test_band_split_sums_back():
    z = rough_surface(64)
    assert np.allclose(sum(bsd.band_split(z, 0.1)), z)


def test_vickers_held_out_facet_algebra():
    # three detectors at arbitrary azimuths, linear response; a map fitted on three facets predicts the fourth
    sys.path.insert(0, str(BENCHMARKS))
    from vickers import plane_basis

    basis = plane_basis()
    assert np.allclose(basis @ basis.T, np.eye(2)) and np.allclose(basis.sum(1), 0)
    azimuths = np.radians([10, 140, 250])
    directions = np.stack([np.cos(azimuths), np.sin(azimuths)], 1)
    slope = np.tan(np.radians(22))
    g = [slope * np.array([np.cos(p), np.sin(p)]) for p in np.radians([5, 95, 185, 275])]
    d2 = [basis @ (1.3 * directions @ gi - (1.3 * directions @ gi).mean()) for gi in g]
    m = np.linalg.lstsq(np.stack(d2[1:]), np.stack(g[1:]), rcond=None)[0]
    assert np.degrees(np.arctan(np.linalg.norm(d2[0] @ m))) == pytest.approx(22, abs=1e-6)


def test_png16_decoder_matches_written_values(tmp_path):
    sys.path.insert(0, str(BENCHMARKS))
    from diligent import read_png16

    rng = np.random.default_rng(2)
    image = rng.integers(0, 65536, size=(5, 4, 3), dtype=np.uint16)
    rows = image.astype(">u2").reshape(5, -1).view(np.uint8)
    lines = []
    for r, row in enumerate(rows):
        if r % 2:  # filter 1 (Sub): store differences to the pixel six bytes earlier
            sub = row.astype(np.int16)
            sub[6:] = (row[6:].astype(np.int16) - row[:-6]) % 256
            lines.append(b"\x01" + sub.astype(np.uint8).tobytes())
        else:
            lines.append(b"\x00" + row.tobytes())

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", 4, 5, 16, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(b"".join(lines)))
        + chunk(b"IEND", b"")
    )
    path = tmp_path / "test.png"
    path.write_bytes(png)
    assert np.array_equal(read_png16(path), image)


@needs_data
def test_brass_height_stack_is_registered_and_sized():
    stack = bsd.height_stack("brass")
    assert stack.pixel_um == pytest.approx(0.0558, abs=1e-3)
    assert 0.6 < np.isfinite(stack.reference).mean() < 0.8
    assert stack.reference_noise_um() < 0.01
