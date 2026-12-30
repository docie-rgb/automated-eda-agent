"""단일 에이전트 베이스라인. 도구, 모델, 프로파일, 검사 코드는 멀티 에이전트와 같다."""
from __future__ import annotations

import time
from datetime import datetime, timezone

import pandas as pd

from agents.loop import run_tool_loop
from agents.prompts import SINGLE
from core.config import Settings
from core.grounding import verify_report
from core.llm import LLMClient, LLMError, make_llm
from core.rules import findings_from_facts, report_from_findings
from core.schemas import NodeSpan, ReportDraft, RunRecord, WorkerResult
from tools.profiling import Dataset, build_profile, profile_facts
from tools.registry import ToolSession, applicable_tools


def run_single(df: pd.DataFrame, tool_budget: int, goal: str = "", name: str = "dataset", mode: str = "live",
               settings: Settings | None = None, llm: LLMClient | None = None, delay: float = 0.0) -> RunRecord:
    """tool_budget 에는 짝이 되는 멀티 에이전트 실행의 실제 도구 호출 수를 넣는다."""
    settings = settings or Settings.from_env()
    ds = Dataset(df, name)
    start = time.time()
    llm = llm or make_llm(mode, settings, delay)
    profile, columns = build_profile(ds), list(df.columns)
    session = ToolSession(ds, applicable_tools(ds.kinds, columns), columns, max(1, tool_budget))
    base = profile_facts(profile)
    payload = {"goal": goal or "일반적인 데이터 탐색", "profile": profile, "profile_facts": base, "columns": columns,
               "column_kinds": ds.kinds, "max_tool_calls": session.max_calls}
    errors, by = [], "llm"
    try:
        # 턴 수는 전체 LLM 호출 한도로만 제한해 단일 에이전트에 불리한 조건을 추가하지 않는다
        draft = run_tool_loop(llm, "single", SINGLE, payload, session, "submit_report", ReportDraft,
                              settings.max_llm_calls, worker=False)
    except LLMError as e:
        errors.append(f"보고서 제출 실패로 규칙 기반 보고서를 만들었습니다: {e}")
        facts = {**base, **{k: v for r in session.results for k, v in r.facts.items()}}
        draft, by = report_from_findings(findings_from_facts(facts), facts), "rules"
    facts = {**base, **{k: v for r in session.results for k, v in r.facts.items()}}
    end = time.time()
    result = WorkerResult(
        task_id="single", analysis_type="general", executed_tools=[r.tool for r in session.results],
        statistical_results=session.results, chart_data=[c for r in session.results for c in r.charts], errors=errors,
        tool_calls=session.records, token_usage=llm.usage_for("single"), started_at=start, finished_at=end)
    return RunRecord(
        architecture="single", mode=llm.mode, model=settings.model if llm.mode == "live" else "mock-rules",
        dataset=name, goal=goal, created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), profile=profile,
        results=[result], spans=[NodeSpan(node="worker", label="단일 에이전트", started_at=start, finished_at=end)],
        report=verify_report(draft, facts, columns, by), llm_calls=llm.records, errors=errors,
        started_at=start, finished_at=end)
