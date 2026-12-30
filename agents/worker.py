"""Worker Node: Send 로 받은 과제 하나를 수행한다."""
from __future__ import annotations

import time

from langgraph.runtime import Runtime

from agents.loop import compact, run_tool_loop
from agents.prompts import WORKER
from core.llm import FatalLLMError
from core.schemas import NodeSpan, WorkerResult, WorkerSubmission
from core.state import RunContext, WorkOrder
from tools.registry import ToolSession


def worker_node(order: WorkOrder, runtime: Runtime[RunContext]) -> dict:
    ctx, task, attempt, start = runtime.context, order["task"], order["attempt"], time.time()
    node = f"worker:{task.task_id}:{attempt}"
    runtime.stream_writer({"event": "worker_started", "task_id": task.task_id, "attempt": attempt})
    session = ToolSession(ctx.dataset, task.allowed_tools, task.target_columns, ctx.settings.max_tool_calls_per_worker)
    payload = {"task_id": task.task_id, "objective": task.objective, "expected_output": task.expected_output,
               "columns": task.target_columns, "column_kinds": {c: ctx.dataset.kinds[c] for c in task.target_columns},
               "max_tool_calls": session.max_calls}
    if order["instruction"]:
        payload["rework_instruction"] = order["instruction"]
    previous = order["previous"]
    inherited = previous.statistical_results if previous else []
    if previous:
        payload["previous_findings"] = [f.model_dump() for f in previous.findings]
        payload["previous_facts"] = {k: v for r in inherited for k, v in compact(r)["facts"].items()}
    submission, errors = WorkerSubmission(findings=[], limitations=[]), []
    try:
        submission = run_tool_loop(ctx.llm, node, WORKER, payload, session, "submit_findings", WorkerSubmission,
                                   ctx.settings.max_llm_turns_per_worker, worker=True)
    except FatalLLMError:
        raise  # 인증 오류 등은 모든 워커에 공통이므로 비용이 더 나가기 전에 중단한다
    except Exception as e:  # 한 워커의 실패가 다른 워커의 결과를 없애지 않게 한다
        errors.append(f"{type(e).__name__}: {e}")
    end, all_results = time.time(), [*inherited, *session.results]
    result = WorkerResult(
        task_id=task.task_id, analysis_type=task.task_type, attempt=attempt,
        executed_tools=[r.tool for r in session.results], statistical_results=all_results,
        findings=submission.findings, chart_data=[c for r in all_results for c in r.charts],
        limitations=submission.limitations, errors=errors, tool_calls=session.records,
        token_usage=ctx.llm.usage_for(node), started_at=start, finished_at=end)
    label = task.title + (" (재작업)" if attempt else "")
    return {"results": [result], "spans": [NodeSpan(node="worker", label=label, started_at=start, finished_at=end)]}
