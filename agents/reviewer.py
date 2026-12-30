"""Review Node: 코드로 검사할 수 있는 것은 규칙으로, 해석의 적절성은 LLM 으로 점검한다."""
from __future__ import annotations

import math
import time

from langgraph.runtime import Runtime

from agents.prompts import REVIEWER
from core.grounding import check_finding
from core.llm import LLMError
from core.schemas import AnalysisTask, Finding, NodeSpan, ReviewOutput, ReviewRecord, WorkerResult, latest_results
from core.state import EDAState, RunContext, WorkOrder
from tools.profiling import Dataset


def check_calculations(facts: dict, ds: Dataset) -> list[str]:
    """원본에서 다시 센 행/결측 수와 비교하고 값의 범위를 확인한다."""
    issues = []
    for key, v in facts.items():
        stat, _, col = key.partition(":")
        if stat == "row_count" and v != len(ds.raw):
            issues.append(f"행 수 불일치: {v} (실제 {len(ds.raw)})")
        elif stat == "missing_count" and col in ds.raw and v != int(ds.raw[col].isna().sum()):
            issues.append(f"{col} 결측치 수 불일치: {v}")
        elif stat == "n" and col in ds.clean and v != int(ds.clean[col].notna().sum()):
            issues.append(f"{col} 표본 수 불일치: {v}")
        elif isinstance(v, float) and not math.isfinite(v):
            issues.append(f"유한하지 않은 값: {key}")
        elif stat in ("corr_pearson", "corr_spearman") and v is not None and abs(v) > 1:
            issues.append(f"상관계수 범위 오류: {key}")
        elif ("_pct" in stat and stat != "ts_change_pct" or stat.endswith("_p")) and v is not None \
                and not 0 <= v <= 100:
            issues.append(f"비율 또는 p값 범위 오류: {key}")
    return issues


def rule_check(result: WorkerResult, task: AnalysisTask, ds: Dataset) -> tuple[list[str], list[Finding]]:
    """(문제 목록, 검증을 통과한 발견사항)"""
    issues = [f"실행 오류: {e}" for e in result.errors]
    facts = result.facts()
    if not result.statistical_results:
        issues.append("성공한 분석 도구가 없습니다")
    if not result.findings:
        issues.append("발견사항이 비어 있습니다")
    issues += check_calculations(facts, ds)
    good = []
    for i, f in enumerate(result.findings, 1):
        problems, _, _ = check_finding(f, facts, list(ds.raw.columns))
        if problems:
            issues.append(f"발견 {i}: " + "; ".join(problems))
        else:
            good.append(f)
    return issues, good


def find_overlaps(results: list[WorkerResult]) -> dict[str, list[str]]:
    """같은 도구를 같은 인자로 실행한 과제 쌍. 결과는 유효하므로 재작업 대신 기록만 한다."""
    owner, notes = {}, {}
    for r in results:
        for c in r.tool_calls:
            sig = (c.tool, repr(sorted((k, sorted(v) if isinstance(v, list) else v) for k, v in c.params.items())))
            if c.status == "ok" and owner.setdefault(sig, r.task_id) != r.task_id:
                notes.setdefault(r.task_id, []).append(f"{c.tool} 호출이 {owner[sig]} 과제와 겹칩니다")
    return notes


def review_node(state: EDAState, runtime: Runtime[RunContext]) -> dict:
    ctx, start = runtime.context, time.time()
    s, tasks = ctx.settings, {t.task_id: t for t in state["tasks"]}
    done = {(r.task_id, r.attempt) for r in state.get("reviews", [])}
    new = [r for r in state["results"] if (r.task_id, r.attempt) not in done]
    current = {r.task_id: r for r in latest_results(state["results"])}
    overlaps, errors = find_overlaps(list(current.values())), []

    verdicts = {}
    reviewable = [r for r in new if r.findings]
    if reviewable:
        payload = {"goal": state["goal"], "results": [
            {"task_id": r.task_id, "objective": tasks[r.task_id].objective, "tools": r.executed_tools,
             "findings": [f.model_dump() for f in r.findings], "limitations": r.limitations,
             "facts": {k: v for k, v in r.facts().items() if any(k in f.evidence_keys for f in r.findings)}}
            for r in reviewable]}
        try:
            out = ctx.llm.structured("review", REVIEWER, payload, ReviewOutput)
            verdicts = {v.task_id: v for v in out.verdicts}
        except LLMError as e:
            errors.append(f"정성 점검을 건너뛰고 규칙 검사만 적용했습니다: {e}")

    reviews, accepted, rework = [], {}, []
    for r in new:
        issues, _ = rule_check(r, tasks[r.task_id], ctx.dataset)
        v = verdicts.get(r.task_id)
        llm_issues = (v.issues or ["코디네이터가 재작업을 요청했습니다"]) if v and not v.acceptable else []
        rec = ReviewRecord(task_id=r.task_id, attempt=r.attempt, rule_issues=issues, llm_issues=llm_issues,
                           notes=overlaps.get(r.task_id, []), decision="accepted")
        if (issues or llm_issues) and r.attempt < s.max_rework_per_task and ctx.llm.budget.available(worker=True):
            rec.decision = "rework"
            rec.rework_instruction = " / ".join([*issues, *llm_issues, v.rework_instruction if v else ""]).strip(" /")
            rework.append(WorkOrder(task=tasks[r.task_id], attempt=r.attempt + 1, instruction=rec.rework_instruction,
                                    previous=r))
        else:
            _, good = rule_check(current[r.task_id], tasks[r.task_id], ctx.dataset)
            accepted[r.task_id] = good
            rec.dropped_findings = [f.statement for f in current[r.task_id].findings if f not in good]
            if issues or llm_issues:
                rec.decision = "accepted_with_issues"
        reviews.append(rec)
    return {"reviews": reviews, "accepted": accepted, "rework": rework, "errors": errors,
            "spans": [NodeSpan(node="review", label="점검", started_at=start, finished_at=time.time())]}
