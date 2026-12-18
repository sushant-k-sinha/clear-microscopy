import numpy as np
import pandas as pd
import pytest

from clear_microscopy import planner, queries
from clear_microscopy.data import sample_dir

HAS_DATA = sample_dir("brass").exists()


def synthetic_universe(n_side=10, informative=True, seed=0):
    rng = np.random.default_rng(seed)
    i, j = np.indices((n_side, n_side)).reshape(2, -1)
    latent = rng.normal(size=i.size)
    table = pd.DataFrame({"id": np.arange(i.size), "i": i, "j": j, "x_um": 2.0 * j, "y_um": 2.0 * i})
    noise = 0.2 if informative else 3.0
    table["f0"] = latent + noise * rng.normal(size=i.size)
    table["f1"] = latent + noise * rng.normal(size=i.size)
    table["qualifies"] = True
    table["truth"] = np.exp(1.0 + 0.6 * latent)
    return queries.Universe("synthetic", "find the largest", "value", table, ["f0", "f1"], "f0", 2.0, 100.0, "test")


def test_tile_gp_predicts_from_informative_features():
    u = synthetic_universe()
    c = u.candidates
    gp = planner.TileGP(c[["f0", "f1"]].to_numpy(), c[["x_um", "y_um"]].to_numpy())
    idx = list(range(0, len(c), 2))
    gp.fit(idx, c.truth.to_numpy()[idx])
    mu, sd = gp.predict()
    held_out = np.setdiff1d(np.arange(len(c)), idx)
    assert np.corrcoef(mu[held_out], np.log(c.truth.to_numpy()[held_out]))[0, 1] > 0.9
    assert gp.loo_skill() > 0.8 and np.all(sd > 0)


def test_stopping_rule_fires_early_when_features_predict_and_recall_is_high():
    u = synthetic_universe()
    r = planner.run_policy(u, "ours", k=5, seed=0)
    assert r["stop_step"] is not None and r["stop_step"] < len(u.candidates) / 2
    assert planner.recall_curve(u, r["order"], 5)[r["stop_step"] - 1] >= 0.8
    assert planner.run_policy(u, "random", k=5, seed=0)["stop_step"] is None


def test_curves_reach_one_after_measuring_everything():
    u = synthetic_universe()
    order = list(range(len(u.candidates)))
    assert planner.recall_curve(u, order, 5)[-1] == 1.0
    assert planner.value_curve(u, order, 5)[-1] == pytest.approx(1.0)


def test_recommend_starts_space_filling_then_ranks():
    u = synthetic_universe()
    nxt, _, status = planner.recommend(u, {}, k=5)
    assert len(nxt) == 4 and not status["stop"]
    truth = u.candidates.truth.to_numpy()
    measured = {i: truth[i] for i in planner._maximin(u.candidates[["x_um", "y_um"]].to_numpy(), 0, 8)}
    nxt, answer, status = planner.recommend(u, measured, k=5)
    assert {"stop", "expected_misses", "model_skill"} <= set(status) and len(answer) == 5
    assert nxt.p_beats_kth.is_monotonic_decreasing


def test_threshold_goal_reports_only_measured_positives():
    u = synthetic_universe()
    u.goal, u.threshold = "threshold", float(np.median(u.candidates.truth))
    truth = u.candidates.truth.to_numpy()
    measured = {i: truth[i] for i in range(10)}
    _, answer, status = planner.recommend(u, measured, k=5)
    assert status["above_measured"] == int((truth[:10] > u.threshold).sum())
    assert set(answer.status) <= {"above (measured)", "above (predicted)"}


def test_threshold_goal_status_during_space_filling_start():
    u = synthetic_universe()
    u.goal, u.threshold = "threshold", float(np.median(u.candidates.truth))
    truth = u.candidates.truth.to_numpy()
    for n in range(4):
        _, answer, status = planner.recommend(u, {i: truth[i] for i in range(n)}, k=5)
        assert status["threshold"] == u.threshold and status["above_measured"] == len(answer)
        assert (answer.measured > u.threshold).all()


def toy_problem(fine_informative, n=64, seed=0):
    rng = np.random.default_rng(seed)
    xy = np.indices((8, 8)).reshape(2, -1).T * 2.0
    latent, extra = rng.normal(size=n), rng.normal(size=n)  # extra: what only a zoom can see
    coarse = latent[:, None] * 0.5 + rng.normal(size=(n, 3))
    fine = np.c_[extra, extra, latent] + 0.1 * rng.normal(size=(n, 3)) if fine_informative else rng.normal(size=(n, 3))
    t = pd.DataFrame(
        {
            "id": np.arange(n),
            "x_um": xy[:, 0],
            "y_um": xy[:, 1],
            "q_true": 1.0,
            "q_survey": 1.0,
            "truth": np.exp(1.0 + 0.5 * latent + 0.6 * extra),
        }
    )
    for k in range(3):
        t[f"c{k}"], t[f"f{k}"] = coarse[:, k], fine[:, k]
    return queries.SurveyProblem(t, ["c0", "c1", "c2"], 144.0, 20.0, True, ["f0", "f1", "f2"], 10.0)


def session_after_afm(problem, n_afm=10):
    session = planner.InstrumentPlanner(problem, k=5)
    for i in np.random.default_rng(3).choice(len(problem.tiles), n_afm, replace=False):
        session.apply("afm", int(i))
    m, _ = session.membership()
    return session, m


def test_zoom_has_value_only_when_native_features_explain_the_residual():
    session, m = session_after_afm(toy_problem(True))
    unmeasured = np.array([i not in session.measured for i in range(len(session.q))])
    _, rho = session.zoom_model()
    assert rho < 0.9 and np.isfinite(session.zoom_value(m, unmeasured)).any()
    _, rho_random = session_after_afm(toy_problem(False))[0].zoom_model()
    assert rho_random > rho


def test_zoom_shrinks_uncertainty_and_costs_its_time():
    session, _ = session_after_afm(toy_problem(True))
    i = next(j for j in range(len(session.q)) if j not in session.measured)
    sd_before = session._sd[i]
    session.apply("zoom", i)
    session.membership()
    assert session._sd[i] < sd_before
    assert session.minutes == pytest.approx(10 * 144 / 60 + 10 / 60)


def test_candidate_table_is_ranked_and_complete():
    session, _ = session_after_afm(toy_problem(True))
    table = session.candidate_table(n=8)
    assert list(table["rank"]) == list(range(1, 9)) and table.p_in_answer.is_monotonic_decreasing
    assert {"x_um", "y_um", "size_um2", "p_cu_rich", "roughness_nm", "next_action", "action_s"} <= set(table.columns)


@pytest.mark.skipif(not HAS_DATA, reason="challenge data not in data/challenge")
def test_brass_instrument_choice_reproduces_reference_replay():
    result = planner.run_instrument_policy(queries.brass_survey_problem(0.05, 0), "voi")
    assert result["stop_minutes"] == pytest.approx(22.93, abs=0.01)
    assert result["stop_hits"] == 4 and result["stop_fp"] == 0


def test_trace_reproduces_the_stopping_step_for_any_delta():
    u = synthetic_universe()
    traced = planner.run_policy(u, "ours", k=5, seed=1, delta=0.2, trace=True)
    plain = planner.run_policy(u, "ours", k=5, seed=1, delta=0.2)
    assert traced["order"] == plain["order"] and traced["stop_step"] == plain["stop_step"]
    assert planner.stop_step(traced["trace"], 0.2) == plain["stop_step"]
    strict = planner.run_policy(u, "ours", k=5, seed=1, delta=0.05)["stop_step"]
    assert planner.stop_step(traced["trace"], 0.05) == strict
