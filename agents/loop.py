"""도구 호출 반복문. 워커와 단일 에이전트가 같은 코드를 쓴다."""
from __future__ import annotations

import json
from typing import TypeVar

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, ValidationError

from core.llm import LLMClient, LLMError, to_human
from core.schemas import ToolResult
from tools.registry import ToolSession

T = TypeVar("T", bound=BaseModel)
MAX_FACTS_PER_RESULT = 200


def compact(result: ToolResult) -> dict:
    """LLM 에 돌려주는 도구 결과. 차트 원자료는 제외한다."""
    items = list(result.facts.items())
    facts = dict(items[:MAX_FACTS_PER_RESULT - 1] + items[-1:])  # 마지막 항목은 표본 수
    out = {"tool": result.tool, "method": result.method, "criteria": result.criteria,
           "facts": facts, "notes": result.notes}
    if result.charts:
        out["charts_shown_to_user"] = [c.title for c in result.charts][:20]  # 그림 자체는 LLM 이 보지 못한다
    if len(facts) < len(result.facts):
        out["omitted_facts"] = len(result.facts) - len(facts)
    return out


def run_tool_loop(llm: LLMClient, node: str, system: str, payload: dict, session: ToolSession, submit_name: str,
                  submit_schema: type[T], max_turns: int, worker: bool) -> T:
    """도구를 호출하다가 submit 도구로 끝낸다. 제출이 없으면 계산된 facts 로 한 번 더 구조화 출력을 요청한다."""
    submit = {"name": submit_name, "description": "분석을 마친 뒤 최종 결과를 제출한다. 반드시 이 도구로 끝낸다.",
              "input_schema": submit_schema.model_json_schema()}
    tools = [*session.schemas(), submit]
    messages = [SystemMessage(content=system), to_human(payload)]
    for _ in range(max_turns):
        try:
            ai = llm.chat(node, messages, tools, worker=worker)
        except LLMError:
            if not session.results:
                raise
            break
        messages.append(ai)
        if not ai.tool_calls:
            messages.append(HumanMessage(content=f"{submit_name} 도구로 결과를 제출하세요."))
            continue
        analysis = [c for c in ai.tool_calls if c["name"] != submit_name]
        for c in ai.tool_calls:
            if c["name"] != submit_name:
                ok, out = session.execute(c["name"], c["args"])
                body = {**compact(out), "remaining_calls": session.remaining} if ok else {"error": out}
            elif analysis:
                ok, body = False, {"error": "같은 턴의 도구 결과를 먼저 확인한 뒤 제출하세요."}
            else:
                try:
                    return submit_schema.model_validate(c["args"])
                except ValidationError as e:
                    ok, body = False, {"error": f"형식 오류: {e.errors(include_url=False, include_input=False)[:5]}"}
            messages.append(ToolMessage(content=json.dumps(body, ensure_ascii=False, default=str),
                                        tool_call_id=c["id"], status="success" if ok else "error"))
    facts = {k: v for r in session.results for k, v in compact(r)["facts"].items()}
    return llm.structured(node, system + "\n도구 호출은 끝났습니다. facts 만 근거로 최종 결과를 작성하세요.",
                          {**payload, "facts": {**payload.get("previous_facts", {}), **facts}}, submit_schema, worker=worker)
