import numpy as np
import pytest

from clear_microscopy import contrast, stacks
from clear_microscopy.data import DATA

needs_data = pytest.mark.skipif(not DATA.exists(), reason="challenge package not in data/challenge")


def _labels_for(kind, seed=0):
    """Explain a synthetic scene and return (truth, label) pairs of features of one kind in the BSD sum."""
    stack, oracle = contrast.synthetic_scene(seed=seed)
    result = contrast.explain(stack, "BSD sum", n_draws=4, seed=seed)
    truth = contrast.oracle_labels(result, oracle["BSD sum"], stack.pixel_um)
    return truth[truth.truth == kind]


def test_relief_only_features_are_labelled_relief():
    rows = _labels_for("relief")
    assert len(rows) > 0 and (rows.label == "relief").mean() >= 0.8


def test_composition_only_features_are_labelled_composition():
    rows = _labels_for("composition")
    assert len(rows) > 0 and (rows.label == "composition").mean() >= 0.8


def test_auc_iou_and_nan_aware_smoothing():
    y = np.r_[np.zeros(50), np.ones(50)]
    assert contrast.auc(y + 0.1, y) == 1.0 and contrast.auc(-y, y) == 0.0
    a = np.zeros((4, 4), bool)
    a[:2] = True
    assert contrast.iou(a, a) == 1.0 and contrast.iou(a, ~a) == 0.0
    image = np.ones((20, 20))
    image[5, 5] = np.nan
    smoothed = contrast.smooth(image, 0.1, 0.3)
    assert np.isnan(smoothed[5, 5]) and np.allclose(smoothed[np.isfinite(smoothed)], 1.0)


def test_cv_score_separates_signal_from_noise():
    rng = np.random.default_rng(1)
    shape = (120, 120)
    reference = (np.indices(shape)[1] > 60).astype(float)
    block_id = contrast.blocks(shape, 0.1, 1.0)
    mask = np.ones(shape, bool)
    signal = [reference + 0.3 * rng.normal(size=shape)]
    noise = [rng.normal(size=shape)]
    assert contrast.cv_score(signal, reference, mask, block_id, "binary")[0] > 0.95
    assert abs(contrast.cv_score(noise, reference, mask, block_id, "binary")[0] - 0.5) < 0.1


def test_evidence_weights_sum_to_total_r2():
    stack, _ = contrast.synthetic_scene(seed=2)
    causes = contrast.cause_maps(stack.material, stack.height_um, stack.pixel_um)
    channel = contrast.blur(stack.electron["SE"], stack.pixel_um)
    weights = contrast.evidence_weights(channel, causes, np.ones(stack.shape, bool), n_pixels=20_000)
    assert sum(weights[g] for g in contrast.GROUPS) == pytest.approx(weights["total R2"], abs=1e-9)


@needs_data
def test_shipped_stack_differs_from_registered():
    registered = stacks.build("polymer")
    shipped = contrast.shipped_stack("polymer")
    a, b = registered.material["FIRE log-stiffness"], shipped.material["FIRE log-stiffness"]
    both = np.isfinite(a) & np.isfinite(b)
    assert both.mean() > 0.1 and not np.allclose(a[both], b[both])


@needs_data
def test_registration_lifts_polymer_segmentation():
    rows = {
        r["metric"]: r
        for r in contrast.segmentation_scorecard("polymer", n_draws=2)
        if r["task"] == "LDPE domains from BSD sum"
    }
    assert rows["auc"]["registered"] > 0.9 > rows["auc"]["as_shipped"] + 0.3


def test_phase_relief_recovers_a_raised_phase():
    rng = np.random.default_rng(0)
    phase = (np.indices((80, 80)).sum(0) // 10) % 2 == 0
    nb = np.where(phase, 1.0, 0.2) + 0.05 * rng.normal(size=phase.shape)
    cu = 1.2 - nb
    height_um = 0.1 * phase + 0.002 * rng.normal(size=phase.shape) + 0.001 * np.indices(phase.shape)[1]
    out = contrast.phase_relief(height_um, nb, cu, sigma_px=0)
    assert abs(out["difference_nm"] - 100) < 5 and out["r"] > 0.9
