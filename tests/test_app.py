from pathlib import Path

import pytest

from clear_microscopy.data import RESULTS

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
PAGES = ["overview", "check", "explain", "measure", "recommend", "ask_claude", "samples"]

pytest.importorskip("streamlit")
needs_results = pytest.mark.skipif(not (RESULTS / "contrast.json").exists(), reason="results not generated")


@needs_results
@pytest.mark.parametrize("sample", ["brass", "polymer", "wire"])
@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exceptions(page, sample):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(APP), default_timeout=60)
    app.session_state["sample_choice"] = sample
    app.run()
    app.switch_page(f"views/{page}.py")
    app.run()
    assert not app.exception, [e.message for e in app.exception]
