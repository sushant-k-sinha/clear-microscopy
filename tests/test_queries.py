import numpy as np
import pandas as pd
import pytest

from clear_microscopy import bsd, queries
from clear_microscopy.data import sample_dir

HAS_DATA = sample_dir("brass").exists()


def test_feature_query_validation_and_description():
    q = queries.FeatureQuery("brass", material="Cu-rich", min_area_um2=1.0, k=3)
    assert q.validate() is q
    assert q.describe() == "brass: Cu-rich features of 1-inf um^2; the 3 with the largest height above surroundings"
    with pytest.raises(ValueError):
        queries.FeatureQuery("brass", material="LDPE").validate()
    with pytest.raises(ValueError):
        queries.FeatureQuery("wire", goal="threshold").validate()


def test_query_from_dict_ignores_unknown_fields():
    q = queries.query_from_dict({"sample": "polymer", "material": "LDPE", "colour": "red"})
    assert q.sample == "polymer" and q.material == "LDPE"


def test_remove_plane_and_roughness():
    rows, cols = np.mgrid[0:40, 0:40]
    plane = 0.01 * cols - 0.02 * rows + 3.0
    assert np.allclose(queries.remove_plane(plane), 0.0, atol=1e-10)
    assert queries.roughness_nm(plane, 0.05) == pytest.approx(0.0, abs=1e-6)
    assert np.isnan(queries.roughness_nm(np.where(rows == 0, np.nan, plane), 0.05))


def test_block_average_keeps_grid_and_mean():
    a = np.arange(64.0).reshape(8, 8)
    b = queries._block(a, 4)
    assert b.shape == a.shape and np.isclose(b.mean(), a.mean()) and len(np.unique(b)) == 4


@pytest.mark.skipif(not HAS_DATA, reason="challenge data not in data/challenge")
def test_requests_reproduce_reference_candidate_sets():
    expected = {"brass": (62, 144.0), "polymer": (72, 244.0), "wire": (45, 160.0)}
    for sample, (n, cost) in expected.items():
        u = queries.REQUESTS[sample]()
        assert len(u.candidates) == n and u.cost_s == cost
        assert u.candidates[u.feature_cols].notna().all().all()


@pytest.mark.skipif(not HAS_DATA or not hasattr(bsd, "quadrant_slope_height"), reason="needs data and the BSD height")
def test_compile_query_filters_by_material_and_size():
    rng = np.random.default_rng(0)
    rows, cols = rng.uniform(50, 450, 40), rng.uniform(50, 450, 40)
    features = pd.DataFrame(
        {
            "id": np.arange(40),
            "target": "SE",
            "row": rows,
            "col": cols,
            "x_um": cols * 0.056,
            "y_um": rows * 0.056,
            "area_um2": rng.uniform(0.2, 3.0, 40),
            "peak_z": rng.uniform(3, 8, 40),
            "polarity": "dark",
            "label": "relief",
            "SE (sd)": rng.normal(size=40),
            "height (nm)": rng.normal(10, 5, 40),
        }
    )
    universe, matching = queries.compile_query(
        queries.FeatureQuery("brass", material="Cu-rich", min_area_um2=1.0), features
    )
    assert (matching.area_um2 >= 1.0).all() and (matching["frac_Cu-rich"] >= 0.5).all()
    assert universe.goal == "top_k" and len(universe.feature_cols) >= 3
