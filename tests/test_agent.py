from types import SimpleNamespace

import pytest

from clear_microscopy.agent import session as S
from clear_microscopy.agent import tools as T
from clear_microscopy.data import DATA, RESULTS

needs_results = pytest.mark.skipif(not (RESULTS / "contrast.json").exists(), reason="results not generated")
needs_data = pytest.mark.skipif(not DATA.exists(), reason="challenge package not in data/challenge")


def test_tool_schemas_are_strict():
    specs = T.tool_specs()
    assert len(specs) == len(T.TOOLS) == 12
    for spec in specs:
        schema = spec["input_schema"]
        assert spec["strict"] and spec["description"]
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])
    assert [name for name, tool in T.TOOLS.items() if tool["approval"]] == ["measure_afm_tile"]


def test_unknown_tool_and_bad_sample_are_reported():
    with pytest.raises(ValueError):
        T.call_tool(T.Lab(), "launch_beam", {})
    with pytest.raises(ValueError):
        T.call_tool(T.Lab(), "check_data_trust", {"sample": "steel"})


@needs_results
def test_result_backed_tools_return_quotable_numbers():
    lab = T.Lab()
    trust = T.call_tool(lab, "check_data_trust", {"sample": "brass"})
    assert any(a["pair"].startswith("brass: EDS") for a in trust["alignments"])
    audit = T.call_tool(lab, "audit_element_maps", {"sample": "polymer"})
    assert audit["supported"] == ["Si"]
    wire = T.call_tool(lab, "estimate_height", {"sample": "wire", "x_um": None, "y_um": None})
    assert wire["available"] is False


@needs_data
def test_plan_and_measurement_round_trip():
    lab = T.Lab()
    plan = T.call_tool(lab, "start_measurement_plan", {"sample": "brass", "k": 3})
    first = plan["first_tiles"][0]["tile_id"]
    measured = T.call_tool(lab, "measure_afm_tile", {"sample": "brass", "tile_id": first})
    assert measured["tiles_measured"] == 1 and lab.instrument_s > 0
    again = T.call_tool(lab, "measure_afm_tile", {"sample": "brass", "tile_id": first})
    assert again["already_measured"]


@needs_data
def test_threshold_plan_reports_status_before_and_after_measuring():
    lab = T.Lab()
    query = {"sample": "polymer", "material": "LDPE", "min_area_um2": 1.0, "goal": "threshold", "threshold_nm": 30}
    plan = T.call_tool(lab, "find_features", query)
    assert "error" not in plan
    status = T.call_tool(lab, "planner_status", {"sample": "polymer"})
    assert status["goal"] == "threshold" and status["above_measured"] == 0
    T.call_tool(lab, "measure_afm_tile", {"sample": "polymer", "tile_id": status["next_candidates"][0]["tile_id"]})
    status = T.call_tool(lab, "planner_status", {"sample": "polymer"})
    assert "error" not in status and status["measured_so_far"] == 1


def _response(blocks, stop):
    usage = SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=0)
    return SimpleNamespace(content=blocks, stop_reason=stop, usage=usage)


class FakeClient:
    """Asks for one approval-gated tool call, then answers in text."""

    def __init__(self):
        self.calls = 0
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            call = SimpleNamespace(
                type="tool_use", id="call-1", name="measure_afm_tile", input={"sample": "brass", "tile_id": 7}
            )
            return _response([call], "tool_use")
        return _response([SimpleNamespace(type="text", text="Done.")], "end_turn")


@pytest.fixture
def fake_tool(monkeypatch):
    ran = []

    def fn(lab, sample, tile_id):
        ran.append(tile_id)
        return {"tile_id": tile_id, "value": 12.5}

    monkeypatch.setitem(T.TOOLS, "measure_afm_tile", {**T.TOOLS["measure_afm_tile"], "fn": fn})
    return ran


def test_session_pauses_for_approval_and_runs_on_approve(fake_tool):
    session = S.Session(client=FakeClient())
    assert session.send("Measure tile 7.") == "awaiting_approval"
    assert fake_tool == []
    assert session.decide({"call-1": True}) == "done"
    assert fake_tool == [7]
    assert session.messages[-2]["content"][0]["tool_use_id"] == "call-1"


def test_session_declined_call_returns_an_error_result(fake_tool):
    session = S.Session(client=FakeClient())
    session.send("Measure tile 7.")
    assert session.decide({"call-1": False}) == "done"
    assert fake_tool == []
    result = session.messages[-2]["content"][0]
    assert result["is_error"] and "declined" in result["content"]


def test_usage_counts_cache_writes_and_prices_the_conversation():
    session = S.Session(model="claude-sonnet-5-5")
    usage = SimpleNamespace(
        input_tokens=1000, output_tokens=2000, cache_read_input_tokens=10_000, cache_creation_input_tokens=4000
    )
    session._count(usage)
    assert session.usage["cache_write"] == 4000 and session.usage["requests"] == 1
    expected = (1000 * 2.0 + 2000 * 10.0 + 10_000 * 0.10 + 4000 * 2.5) / 1e6
    assert abs(session.cost_usd() - expected) < 1e-12
