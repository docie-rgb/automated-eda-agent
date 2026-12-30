"""Synthesize Node: 검증된 발견사항을 보고서 하나로 통합한다."""
from __future__ import annotations

import time

from langgraph.runtime import Runtime

from agents.prompts import SYNTHESIZER
from core.grounding import verify_report
from core.llm import LLMError
from core.rules import report_from_findings
from core.schemas import NodeSpan, ReportDraft, latest_results
from core.state import EDAState, RunContext
from tools.profiling import profile_facts


def synthesize_node(state: EDAState, runtime: Runtime[RunContext]) -> dict:
    ctx, start = runtime.context, time.time()
    results = latest_results(state["results"])
    facts = profile_facts(state["profile"])
    for r in results:
        facts.update(r.facts())
    accepted = state.get("accepted", {})
    unresolved = {r.task_id: r.llm_issues for r in state["reviews"]
                  if r.decision == "accepted_with_issues" and r.llm_issues}
    cited = {k for fs in accepted.values() for f in fs for k in f.evidence_keys} | set(profile_facts(state["profile"]))
    payload = {"goal": state["goal"] or "일반적인 데이터 탐색",
               "facts": {k: v for k, v in facts.items() if k in cited},
               "results": [{"task_id": r.task_id, "findings": [f.model_dump() for f in accepted.get(r.task_id, [])],
                            "limitations": r.limitations, "unresolved_issues": unresolved.get(r.task_id, [])}
                           for r in results]}
    errors, by = [], "llm"
    try:
        draft = ctx.llm.structured("synthesize", SYNTHESIZER, payload, ReportDraft)
    except LLMError as e:
        errors.append(f"종합 단계 실패로 규칙 기반 보고서를 만들었습니다: {e}")
        draft, by = report_from_findings([f for fs in accepted.values() for f in fs], facts), "rules"
    failed = [r.task_id for r in results if not accepted.get(r.task_id)]
    if failed:
        draft.limitations.append(f"다음 과제는 검증된 결과를 얻지 못했습니다: {', '.join(failed)}")
    report = verify_report(draft, facts, list(ctx.dataset.raw.columns), by)
    return {"report": report, "errors": errors,
            "spans": [NodeSpan(node="synthesize", label="종합", started_at=start, finished_at=time.time())]}
