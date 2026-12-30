"""Plan Node: 프로파일과 목적에 맞는 과제를 동적으로 만든다."""
from __future__ import annotations

import time

from langgraph.runtime import Runtime

from agents.prompts import PLANNER
from core.config import Settings
from core.llm import LLMError
from core.rules import rule_based_plan
from core.schemas import AnalysisTask, NodeSpan, PlanOutput
from core.state import EDAState, RunContext
from tools.registry import TASK_TOOLS, TOOLS, applicable_tools


def sanitize_plan(plan: PlanOutput, kinds: dict[str, str], settings: Settings) -> tuple[list[AnalysisTask], list[str]]:
    """프롬프트를 믿지 않고 과제 수, 열, 도구를 코드로 제한한다."""
    tasks, notes, seen_ids, seen_work = [], [], set(), set()
    for t in plan.tasks:
        cols = list(dict.fromkeys(c for c in t.target_columns if c in kinds))
        if len(cols) < len(set(t.target_columns)):
            notes.append(f"{t.task_id}: 존재하지 않는 열을 제외했습니다.")
        permitted = [x for x in TASK_TOOLS[t.task_type] if x in applicable_tools(kinds, cols)]
        tools = [x for x in dict.fromkeys(t.allowed_tools) if x in permitted]
        if len(tools) < len(set(t.allowed_tools)):
            notes.append(f"{t.task_id}: 유형이나 데이터에 맞지 않는 도구를 제외했습니다.")
        if not tools:
            notes.append(f"{t.task_id}: 실행할 수 있는 도구가 없어 과제를 제외했습니다.")
            continue
        work = (t.task_type, frozenset(cols), frozenset(tools))
        if work in seen_work:
            notes.append(f"{t.task_id}: 다른 과제와 같아 제외했습니다.")
            continue
        tid = t.task_id
        while tid in seen_ids:
            tid += "_x"
        seen_ids.add(tid)
        seen_work.add(work)
        tasks.append(t.model_copy(update={"task_id": tid, "target_columns": cols, "allowed_tools": tools}))
    if len(tasks) > settings.max_tasks:
        notes.append(f"과제 {len(tasks)}개 중 상한 {settings.max_tasks}개만 실행합니다.")
    return tasks[:settings.max_tasks], notes


def plan_node(state: EDAState, runtime: Runtime[RunContext]) -> dict:
    ctx, start = runtime.context, time.time()
    kinds, s, errors = ctx.dataset.kinds, ctx.settings, []
    payload = {"goal": state["goal"] or "일반적인 데이터 탐색", "profile": state["profile"], "max_tasks": s.max_tasks,
               "max_tool_calls": s.max_tool_calls_per_worker, "task_tools": TASK_TOOLS,
               "tool_descriptions": {k: v.description for k, v in TOOLS.items()}}
    try:
        plan = ctx.llm.structured("plan", PLANNER, payload, PlanOutput)
        tasks, notes = sanitize_plan(plan, kinds, s)
        if not tasks:
            raise LLMError("실행할 수 있는 과제가 없습니다.")
    except LLMError as e:
        errors.append(f"계획 수립 실패로 규칙 기반 계획을 사용했습니다: {e}")
        plan = rule_based_plan(state["profile"], state["goal"], s.max_tasks)
        tasks, notes = sanitize_plan(plan, kinds, s)
    return {"tasks": tasks, "plan_rationale": plan.rationale, "errors": errors + notes,
            "spans": [NodeSpan(node="plan", label="계획", started_at=start, finished_at=time.time())]}
