"""공개 준비: 실제 실행 제한, 사전 고지, 확정 결과 보존."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import compare
import verify_results
from core.config import Settings
from ui.access import MAX_DAILY_COST, MAX_DAILY_RUNS, MAX_SESSION_RUNS, RESERVE_USD, Limits, LiveGuard

APP = str(Path(__file__).resolve().parent.parent / "app.py")
LIVE = "Claude 실제 실행 (유료)"


def launch(monkeypatch, enabled="true"):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-key")
    monkeypatch.setenv("EDA_ENABLE_LIVE", enabled)
    return AppTest.from_file(APP, default_timeout=60).run()


@pytest.mark.parametrize("enabled", ["", "false"])
def test_key_alone_does_not_open_live_runs(monkeypatch, enabled):
    app = launch(monkeypatch, enabled)
    assert not app.exception and app.sidebar.radio(key="mode").disabled


def test_live_run_needs_notice_and_consent(monkeypatch):
    app = launch(monkeypatch)
    assert app.sidebar.radio(key="mode").value != LIVE
    app.sidebar.radio(key="mode").set_value(LIVE).run()
    notice = " ".join(w.value for w in app.sidebar.warning)
    assert "비용이 발생합니다" in notice and "외부로 전송" in notice
    assert app.sidebar.button[0].disabled
    app.sidebar.checkbox[0].check().run()
    assert not app.sidebar.button[0].disabled
    app.sidebar.selectbox(key="sample").select_index(1).run()
    assert app.sidebar.button[0].disabled  # 데이터를 바꾸면 다시 동의해야 한다


def test_session_limit_blocks_before_any_call(monkeypatch):
    monkeypatch.setattr("graph.run_multi", lambda *a, **k: pytest.fail("API 실행이 시작됨"))
    app = launch(monkeypatch)
    app.session_state["live_runs"] = MAX_SESSION_RUNS
    app.sidebar.radio(key="mode").set_value(LIVE).run()
    app.sidebar.checkbox[0].check().run()
    app.sidebar.button[0].click().run()
    assert any("모두 사용했습니다" in e.value for e in app.error)


def test_agreed_live_run_is_counted_and_consent_resets(monkeypatch):
    """실제 API 대신 모의 LLM 으로 바꿔 끼워 실제 실행 경로를 끝까지 확인한다."""
    import graph
    original, modes = graph.run_multi, []

    def fake(df, **kw):
        modes.append(kw["mode"])
        return original(df, **{**kw, "mode": "mock"})

    monkeypatch.setattr(graph, "run_multi", fake)
    app = launch(monkeypatch)
    app.sidebar.radio(key="mode").set_value(LIVE).run()
    app.sidebar.checkbox[0].check().run()
    app.sidebar.button[0].click().run()
    assert not app.exception and modes == ["live"] and app.session_state["live_runs"] == 1
    app.run()
    assert app.sidebar.button[0].disabled and not app.sidebar.checkbox[0].value


def test_daily_count_cost_and_concurrency_limits():
    guard = LiveGuard()
    with guard.run(Limits(3, 2, 1.0)):
        with pytest.raises(PermissionError, match="실행 중"):
            guard.run(Limits(3, 2, 1.0)).__enter__()
        guard.settle(0.01)
    with guard.run(Limits(3, 2, 1.0)):
        pass
    with pytest.raises(PermissionError, match="한도"):
        guard.run(Limits(3, 2, 1.0)).__enter__()
    costly = LiveGuard()
    with costly.run(Limits(3, 30, 0.1)):
        costly.settle(0.1)
    assert "한도" in costly.refusal(Limits(3, 30, 0.1))


def test_interrupted_run_keeps_its_reservation():
    guard, limits = LiveGuard(), Limits(3, 30, RESERVE_USD * 1.5)
    with pytest.raises(RuntimeError):
        with guard.run(limits):
            raise RuntimeError
    assert "한도" in guard.refusal(limits)


@pytest.mark.parametrize("raw, expected", [("999", MAX_DAILY_COST), ("inf", MAX_DAILY_COST), ("nan", 0), ("-1", 0), ("abc", 0), ("", 0.5)])
def test_limits_cannot_be_removed_by_configuration(monkeypatch, raw, expected):
    monkeypatch.setenv("EDA_DAILY_COST_LIMIT_USD", raw)
    limits = Limits.load(Settings(session_run_limit=9999, daily_run_limit=9999))
    assert limits == Limits(MAX_SESSION_RUNS, MAX_DAILY_RUNS, expected)


def test_stored_live_and_mock_results_are_labelled(monkeypatch):
    app = launch(monkeypatch, "")
    app.sidebar.radio(key="source").set_value("저장된 결과 보기").run()
    pick = app.sidebar.selectbox(key="stored_pick")
    for prefix, live in (("[본 실험, 실제 모델]", True), ("[모의 LLM]", False)):
        pick.set_value(next(o for o in pick.options if o.startswith(prefix))).run()
        app.sidebar.button[0].click().run()
        assert not app.exception
        assert any("실제 Claude API로 실행해" in x.value for x in app.success) == live
        assert any("모의 LLM 결과입니다" in x.value for x in app.warning) != live


def test_each_worker_shows_its_task_and_returned_findings(monkeypatch):
    app = launch(monkeypatch, "")
    app.sidebar.button[0].click().run()
    run, shown = app.session_state["run"], [m.value for m in app.markdown]
    assert not app.exception and run.tasks and all(r.findings for r in run.results)
    assert all(f"**지시** {t.objective}" in shown for t in run.tasks)
    assert all(f"- {f.statement}" in shown for r in run.results for f in r.findings)


def test_final_results_are_intact_and_reproducible():
    assert verify_results.changed_files() == [] and verify_results.recomputed_differences() == []


def test_new_experiments_cannot_write_to_the_final_results():
    final = verify_results.FINAL.resolve()
    assert all(final not in p.resolve().parents and p.resolve() != final for p in (compare.BENCH, compare.REPORTS))
