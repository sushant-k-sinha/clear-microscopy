import numpy as np
import pandas as pd
import pytest

from clear_microscopy import uncertainty


def synthetic_records(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    d = rng.uniform(0, 6, n)
    relief = rng.uniform(1, 20, n)
    err = rng.normal(0, 1, n) * (relief + uncertainty.RELIEF_FLOOR_NM) * (1 + 0.3 * d)
    return pd.DataFrame({"fold": rng.integers(0, 4, n), "d_um": d, "relief_nm": relief, "err_nm": err})


def test_conformal_coverage_is_close_to_nominal():
    rows = pd.DataFrame(uncertainty.coverage(synthetic_records()))
    by_level = rows.groupby("level").coverage.mean()
    assert by_level[0.68] == pytest.approx(0.68, abs=0.03)
    assert by_level[0.95] == pytest.approx(0.95, abs=0.02)


def test_relief_scaling_narrows_intervals_on_smooth_pixels():
    table = uncertainty.conformal_table(synthetic_records())
    narrow = uncertainty.halfwidth_nm(table, np.array([1.0]), np.array([1.0]))
    wide = uncertainty.halfwidth_nm(table, np.array([1.0]), np.array([20.0]))
    assert narrow[0] < wide[0]


def test_distance_to_mask():
    mask = np.zeros((5, 5), bool)
    mask[2, 2] = True
    d = uncertainty.distance_to(mask, 0.5)
    assert d[2, 2] == 0 and d[2, 4] == pytest.approx(1.0)


def test_novelty_flags_unseen_features():
    rng = np.random.default_rng(1)
    f = rng.normal(size=(40, 40, 4))
    train = np.zeros((40, 40), bool)
    train[:20] = True
    f[35, 35] = 50.0
    score = uncertainty.novelty(f, train, n_components=4)
    assert score[35, 35] > 5 and np.median(score[train]) < 1
