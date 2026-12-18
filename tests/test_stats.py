import numpy as np

from clear_microscopy import stats


def test_wilson_interval_matches_a_textbook_case():
    low, high = stats.wilson_interval(8, 10)
    assert abs(low - 0.4902) < 1e-3 and abs(high - 0.9433) < 1e-3
    assert all(np.isnan(stats.wilson_interval(0, 0)))


def test_bootstrap_interval_contains_the_mean_and_shrinks_with_n():
    rng = np.random.default_rng(0)
    small, large = rng.normal(size=20), rng.normal(size=2000)
    lo_s, hi_s = stats.bootstrap_mean_interval(small)
    lo_l, hi_l = stats.bootstrap_mean_interval(large)
    assert lo_s < small.mean() < hi_s and (hi_l - lo_l) < (hi_s - lo_s)


def test_kappa_is_one_for_identical_labels_and_near_zero_for_independent_ones():
    labels = np.array(["relief", "composition", "both"] * 50)
    assert stats.cohen_kappa(labels, labels) == 1.0
    rng = np.random.default_rng(0)
    assert abs(stats.cohen_kappa(rng.choice(labels, 3000), rng.choice(labels, 3000))) < 0.05
    # one disagreement in four items with balanced labels: observed 0.75, chance 0.5
    assert stats.cohen_kappa(["a", "a", "b", "b"], ["a", "b", "b", "b"]) == 0.5
