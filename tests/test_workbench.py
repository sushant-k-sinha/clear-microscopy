import numpy as np
import pandas as pd
from scipy import ndimage

from clear_microscopy import bsd, planner, workbench
from clear_microscopy.queries import Universe


def toy_universe():
    rng = np.random.default_rng(0)
    cols, rows = np.meshgrid(np.arange(6), np.arange(5))
    feature = rng.normal(size=30)
    tiles = pd.DataFrame(
        {
            "id": np.arange(30),
            "i": rows.ravel(),
            "j": cols.ravel(),
            "x_um": cols.ravel() * 2.0,
            "y_um": rows.ravel() * 2.0,
            "f": feature,
            "qualifies": True,
            "truth": np.exp(feature + 0.1 * rng.normal(size=30)),
        }
    )
    return Universe("toy", "the top 3", "value", tiles, ["f"], "f", 2.0, 60.0, "one minute per tile")


def test_a_saved_request_round_trips_and_a_replayed_session_measures_recorded_values(tmp_path):
    universe = toy_universe()
    workbench.save_request(universe, tmp_path)
    back = workbench.load_request("toy", tmp_path)
    pd.testing.assert_frame_equal(back.candidates, universe.candidates, check_dtype=False)
    measured = {}
    for _ in range(25):
        suggested, _, status = planner.recommend(back, measured, k=3)
        if status["stop"] or suggested.empty:
            break
        measured = workbench.measure(back, measured, suggested.index[0])
    assert len(measured) >= 4
    assert all(measured[row] == back.candidates.truth.iloc[row] for row in measured)
    assert len(workbench.true_top(back, 3)) == 3


def test_anchor_tiles_do_not_overlap_and_the_held_out_area_keeps_a_guard_band():
    n, pixel_um = 160, 0.1
    reference = np.full((n, n), np.nan)
    reference[10:150, 10:150] = 0.0
    quadrants = {k: np.ones((n, n)) for k in bsd.QUADRANTS}
    sfs = np.random.default_rng(1).normal(size=(n, n))
    inputs = bsd.HeightStack("toy", pixel_um, (0, 15.9, 0, 15.9), quadrants, np.ones((n, n)), reference, reference, sfs)
    train, test = workbench.anchor_tiles(inputs, 4, "random", seed=0)
    side = int(round(workbench.TILE_UM / pixel_um))
    assert train.sum() == 4 * side * side
    assert not (test & ndimage.binary_dilation(train, iterations=workbench.GUARD_PX)).any()
