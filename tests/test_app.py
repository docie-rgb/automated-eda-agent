from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    return AppTest.from_file(APP, default_timeout=60).run()


def test_starts_without_api_key(app):
    assert not app.exception and app.sidebar.radio(key="mode").disabled


def test_mock_run_is_labelled(app):
    app.sidebar.button[0].click().run()
    assert not app.exception and app.session_state["run"].mode == "mock"
    assert any("모의 LLM 결과입니다" in w.value for w in app.warning)
