import re
import time
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from agents.planner import sanitize_plan
from baseline import run_single
from core.config import Settings
from core.grounding import check_finding, inspect_finding
from core.llm import Budget, BudgetExceeded, ClaudeLLM, FatalLLMError, LLMError, MockLLM
from core.metrics import evaluate, load_truth
from core.schemas import AnalysisTask, Finding, PlanOutput, ReportDraft, ReviewOutput, TaskVerdict
from graph import run_multi


def mock(settings, cls=MockLLM, delay=0.0):
    return cls(settings, Budget(settings), delay)


def finding(text, keys, category="statistic", columns=("x",)):
    return Finding(category=category, statement=text, columns=list(columns), evidence_keys=keys, severity="info")


# ---------- 숫자 근거 검증 ----------
FACTS = {"mean:x": 12.345, "corr_pearson:x~y": -0.812, "p:x": 0.0003, "ratio:x": 0.25, "outlier_count_iqr1.5:x": 8, "row_count": 1200}


@pytest.mark.parametrize("text,keys,ok", [
    ("평균은 12.3입니다", ["mean:x"], True), ("평균은 12.35입니다", ["mean:x"], True), ("평균은 12.9입니다", ["mean:x"], False),
    ("음의 상관 0.81", ["corr_pearson:x~y"], True), ("p<0.001 수준", ["p:x"], True), ("비율은 25%", ["ratio:x"], True),
    ("1,200행 중 이상치 8건", ["outlier_count_iqr1.5:x"], True), ("이상치 9건", ["outlier_count_iqr1.5:x"], False),
    ("IQR 1.5배 기준", ["outlier_count_iqr1.5:x"], True), ("3개 집단의 평균은 12.3", ["mean:x"], True),
    ("근거 없음", [], False), ("없는 키", ["mean:z"], False)])
def test_number_grounding(text, keys, ok):
    assert (not check_finding(finding(text, keys), FACTS, ["x", "y"])[0]) is ok


def test_causal_language_is_flagged():
    f = finding("y 가 x 의 증가를 초래합니다", ["corr_pearson:x~y"], "relationship")
    assert check_finding(f, FACTS, ["x", "y"])[0]


# ---------- 계획 ----------
def task(tid="t", cols=("x",), tools=("describe_numeric",), kind="descriptive"):
    return AnalysisTask(task_id=tid, task_type=kind, title=tid, objective="", target_columns=list(cols),
                        allowed_tools=list(tools), expected_output="")


def test_plan_is_restricted_by_code(settings):
    kinds = {f"c{i}": "numeric" for i in range(9)}
    many = [task(f"t{i}", [f"c{i}"]) for i in range(9)]
    assert len(sanitize_plan(PlanOutput(rationale="", tasks=many), kinds, settings)[0]) == settings.max_tasks
    bad = [task("a", ["없는열"]), task("b", ["c1", "없는열"], ["describe_numeric", "analyze_time_series"]), task("b", ["c2"])]
    tasks, _ = sanitize_plan(PlanOutput(rationale="", tasks=bad), kinds, settings)
    assert [(t.task_id, t.target_columns, t.allowed_tools) for t in tasks] == [
        ("b", ["c1"], ["describe_numeric"]), ("b_x", ["c2"], ["describe_numeric"])]


def test_worker_count_depends_on_data(sample):
    counts = {n: len(run_multi(sample(n), mode="mock").tasks) for n in "abc"}
    assert counts == {"a": 1, "b": 4, "c": 5}


# ---------- 실행 제어 ----------
def test_workers_overlap_in_time(sample):
    run = run_multi(sample("c"), mode="mock", delay=0.2)
    w = [s for s in run.spans if s.node == "worker"]
    assert len(w) == 5 and max(s.started_at for s in w) < min(s.finished_at for s in w)


def test_failed_worker_is_reassigned_alone_and_others_survive(sample):
    class Broken(MockLLM):
        def chat(self, node, messages, tools, worker=False):
            if node.startswith("worker:relationship_1"):
                raise LLMError("고의 실패")
            return super().chat(node, messages, tools, worker)

    s = Settings()
    run = run_multi(sample("b"), settings=s, llm=mock(s, Broken))
    attempts = sorted((r.task_id, r.attempt) for r in run.results)
    assert attempts.count(("relationship_1", 1)) == 1 and max(a for _, a in attempts) == s.max_rework_per_task
    assert [t for t, a in attempts if a == 1] == ["relationship_1"]
    assert all(r.findings for r in run.results if r.task_id != "relationship_1")
    assert any("relationship_1" in x for x in run.report.limitations)


def test_reviewer_rejection_triggers_one_rework(sample):
    class Strict(MockLLM):
        def _structured(self, system, payload, schema):
            if schema is ReviewOutput:
                return ReviewOutput(verdicts=[TaskVerdict(task_id=r["task_id"], acceptable=r["task_id"] != "quality_1",
                                                          issues=["해석 부족"], rework_instruction="다시")
                                              for r in payload["results"]]), 0, 0
            return super()._structured(system, payload, schema)

    s = Settings()
    run = run_multi(sample("b"), settings=s, llm=mock(s, Strict))
    assert [r.decision for r in run.reviews if r.task_id == "quality_1"] == ["rework", "accepted_with_issues"]
    assert sum(r.attempt for r in run.results) == 1


def test_ungrounded_finding_never_reaches_the_report(sample):
    class Liar(MockLLM):
        def _chat(self, messages, tools):
            ai, *u = super()._chat(messages, tools)
            for c in ai.tool_calls:
                if c["name"] == "submit_findings":
                    c["args"]["findings"].append(finding("평균은 99999.9입니다", ["row_count"], columns=[]).model_dump())
            return ai, *u

    s = Settings()
    run = run_multi(sample("a"), settings=s, llm=mock(s, Liar))
    assert run.reviews[-1].dropped_findings and all("99999.9" not in i.statement for i in run.report.items)


def test_tool_limit_holds_for_a_greedy_worker(sample):
    class Greedy(MockLLM):
        def _chat(self, messages, tools):
            if any(t["name"] == "submit_report" for t in tools):
                return super()._chat(messages, tools)
            cols = {"columns": ["income"]}
            return AIMessage(content="", tool_calls=[{"name": tools[0]["name"], "args": cols, "id": str(i)} for i in range(9)]), 0, 0

    s = Settings()
    run = run_multi(sample("b"), settings=s, llm=mock(s, Greedy))
    assert all(r.used_tool_calls() <= s.max_tool_calls_per_worker for r in run.results)


def test_llm_call_limit_still_produces_a_report(sample):
    s = Settings(max_llm_calls=5, reserved_llm_calls=3)
    llm = mock(s)
    run = run_multi(sample("b"), settings=s, llm=llm)
    assert len(llm.records) <= 5 and run.report.items


def test_time_limit_blocks_calls():
    b = Budget(Settings(max_run_seconds=0.01, reserved_seconds=0))
    time.sleep(0.02)
    with pytest.raises(BudgetExceeded):
        b.acquire()


def test_fatal_error_stops_the_run(sample):
    class Unauthorized(MockLLM):
        def _structured(self, *a):
            raise FatalLLMError("인증 실패")

    s = Settings()
    llm = mock(s, Unauthorized)
    with pytest.raises(FatalLLMError):
        run_multi(sample("a"), settings=s, llm=llm)
    assert len(llm.records) == 1


# ---------- 베이스라인과 평가 ----------
@pytest.mark.parametrize("name", ["a", "b", "c"])
def test_baseline_respects_the_multi_agent_budget(sample, name):
    multi = run_multi(sample(name), name=f"dataset_{name}", mode="mock")
    single = run_single(sample(name), multi.tool_call_count, name=f"dataset_{name}", mode="mock")
    assert single.tool_call_count <= multi.tool_call_count
    for run in (multi, single):
        m = evaluate(run, load_truth(f"dataset_{name}"))
        assert m["value_accuracy"] == 1 and m["unsupported_rate"] == 0


def test_metric_counts_false_quality_claims(sample):
    run = run_single(sample("a"), 4, name="dataset_a", mode="mock")
    item = run.report.items[0].model_copy(update={"category": "missing", "columns": ["exam_score"], "severity": "warning"})
    run.report.items.append(item)
    assert evaluate(run, load_truth("dataset_a"))["unsupported_rate"] > 0


def test_agents_cannot_see_ground_truth():
    root = Path(__file__).resolve().parent.parent
    files = [*root.glob("agents/*.py"), *root.glob("tools/*.py"), root / "graph.py", root / "baseline.py"]
    assert not [f.name for f in files if re.search(r"ground_truth|core\.metrics|load_truth", f.read_text(encoding="utf-8"))]


def test_live_request_has_no_rejected_parameters(monkeypatch):
    """실제 호출 없이 요청 본문만 만들어 현재 모델이 거부하는 인자가 없는지 확인한다."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-real-key")
    s = Settings()
    model = ClaudeLLM(s, Budget(s))._model()
    tool = {"name": "submit_report", "description": "d", "input_schema": ReportDraft.model_json_schema()}
    body = model._get_request_payload("hi", **model.bind_tools([tool]).kwargs)
    structured = model.with_structured_output(ReportDraft, method="json_schema", include_raw=True)
    bound = structured.steps__["raw"] if hasattr(structured, "steps__") else structured.first.steps__["raw"]
    body2 = model._get_request_payload("hi", **bound.kwargs)
    for b in (body, body2):
        assert b["model"] == s.model and b["thinking"] == {"type": "adaptive"} and b["output_config"]["effort"] == "medium"
        assert not {"temperature", "top_p", "top_k"} & {k for k, v in b.items() if v is not None}
        assert b.get("tool_choice", {"type": "auto"})["type"] == "auto"
    assert body2["output_config"]["format"]["type"] == "json_schema"


def test_rework_tool_calls_count_toward_the_single_agent_budget(sample):
    class RejectOnce(MockLLM):
        def _structured(self, system, payload, schema):
            if schema is ReviewOutput:
                return ReviewOutput(verdicts=[TaskVerdict(task_id=r["task_id"], acceptable=False, issues=["다시"],
                                                          rework_instruction="") for r in payload["results"]]), 0, 0
            return super()._structured(system, payload, schema)

    s = Settings()
    run = run_multi(sample("a"), settings=s, llm=mock(s, RejectOnce))
    assert run.tool_calls_by_task() == {"general_1": [4, 4]} and run.tool_call_count == 8


def test_haiku_long_prompt_price_is_per_call():
    from core.config import cost_usd
    assert cost_usd("claude-haiku-5-5", 100_000, 0) == pytest.approx(0.01)
    assert cost_usd("claude-haiku-5-5", 200_000, 0) == pytest.approx(0.10)


# ---------- 실제 Haiku 시험 실행에서 나온 오탐과 누락 ----------
REAL = {"ts_trend_p:sum:units@month|store=부산점": 0.082, "mean:units": 201.784, "outlier_count_iqr1.5:revenue": 6,
        "outlier_pct_iqr1.5:revenue": 0.273598, "row_count": 2193}


@pytest.mark.parametrize("text,keys,cols,ok,gaps", [
    ("부산점은 p=0.082로 5% 수준에서 유의하지 않다", ["ts_trend_p:sum:units@month|store=부산점"], ["units"], True, 0),
    ("p>0.05로 유의하지 않다", ["ts_trend_p:sum:units@month|store=부산점"], ["units"], True, 0),
    ("2024~2025년 평균은 201.8", ["mean:units"], ["units"], True, 0),
    ("평균은 약 200이다", ["mean:units"], ["units"], True, 0), ("평균은 200이다", ["mean:units"], ["units"], False, 0),
    ("6건(0.27%)", ["outlier_count_iqr1.5:revenue"], ["revenue"], True, 1),
    ("6건(0.27%)", ["outlier_count_iqr1.5:revenue"], ["units"], False, 0),   # 다른 열의 값은 인정하지 않는다
    ("6건(0.31%)", ["outlier_count_iqr1.5:revenue"], ["revenue"], False, 0),  # 계산된 적 없는 값
    ("전체의 5%가 해당한다", ["mean:units"], ["units"], False, 0)])
def test_grounding_on_real_sentences(text, keys, cols, ok, gaps):
    problems, _, _, uncited = inspect_finding(finding(text, keys, columns=cols), REAL, ["units", "revenue", "store"])
    assert (not problems) is ok and len(uncited) == gaps


def test_peak_statement_is_not_credited_as_a_declining_trend():
    from core.metrics import _reports_result
    from core.schemas import CheckedItem
    target = load_truth("dataset_c")["key_results"][1]
    item = lambda key: CheckedItem(section="additional", category="trend", statement="대전점", columns=["units_sold"],  # noqa: E731
                                   evidence_keys=[key], severity="info", grounded=True)
    assert not _reports_result(item("ts_peak_value:sum:units_sold@month|store=대전점"), target)
    for stat in ("ts_slope_per_period", "ts_change_pct"):
        assert _reports_result(item(f"{stat}:sum:units_sold@month|store=대전점"), target)
    assert not _reports_result(item("ts_change_pct:sum:units_sold@month|store=강남점"), target)


def test_rework_inherits_previous_results(sample):
    class FixCitation(MockLLM):
        def _chat(self, messages, tools):
            import json
            payload = json.loads(messages[1].content)
            if "rework_instruction" in payload:
                assert payload["previous_findings"] and payload["previous_facts"]
                f = finding("행 수 확인", ["missing_count:exam_score"], columns=["exam_score"]).model_dump()
                return AIMessage(content="", tool_calls=[{"name": "submit_findings", "id": "1",
                                                          "args": {"findings": [f], "limitations": []}}]), 0, 0
            ai, *u = super()._chat(messages, tools)
            for c in ai.tool_calls:
                if c["name"] == "submit_findings":
                    c["args"]["findings"].append(finding("값은 777.7", ["row_count"], columns=[]).model_dump())
            return ai, *u

    s = Settings()
    run = run_multi(sample("a"), settings=s, llm=mock(s, FixCitation))
    assert run.tool_calls_by_task() == {"general_1": [4, 0]} and run.reviews[-1].decision == "accepted"


def test_citation_typo_is_separated_from_wrong_content(sample):
    from core.grounding import verify_report
    run = run_single(sample("b"), 9, name="dataset_b", mode="mock")
    truth, facts = load_truth("dataset_b"), run.tool_facts()
    base = finding("income 결측치가 36건 있습니다", ["missing_count:income"], "missing", ["income"])
    typo = base.model_copy(update={"evidence_keys": ["missing_count:income", "missing_cnt:income"]})
    wrong = base.model_copy(update={"statement": "income 결측치가 99건 있습니다"})
    draft = ReportDraft(key_findings=[base, typo, wrong], items=[], limitations=[], next_steps=[])
    run.report = verify_report(draft, facts, list(sample("b").columns), "llm")
    m = evaluate(run, truth)
    assert (m["citation_errors"], m["content_errors"]) == (1, 1)


def test_live_run_is_blocked_after_the_protocol_changes(monkeypatch, tmp_path):
    import compare
    monkeypatch.setattr(compare, "PROTOCOL", tmp_path / "protocol.json")
    s = Settings()
    assert compare.protocol_changes(s)
    compare.freeze(s, 5)
    assert compare.protocol_changes(s) == []
    assert compare.protocol_changes(Settings(effort="high")) == ["설정값"]


def test_failed_run_is_recorded_not_dropped():
    import compare

    def boom():
        raise FatalLLMError("고의 실패")

    row, run = compare.attempt(boom, {"run": 1, "dataset": "dataset_a", "architecture": "multi"}, {}, "test")
    assert run is None and row["status"] == "failed" and "고의 실패" in row["failure"]


def test_report_requires_key_findings():
    with pytest.raises(ValueError):
        ReportDraft(key_findings=[], items=[], limitations=[], next_steps=[])
