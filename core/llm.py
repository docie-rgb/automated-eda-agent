"""LLM 호출 계층. 호출 수, 시간, 토큰을 한 곳에서 집계하고 제한한다."""
from __future__ import annotations

import json
import os
import threading
import time
from typing import TypeVar

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel

from core.config import Settings
from core.schemas import LLMCallRecord, TokenUsage

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """이 호출만 실패. 노드는 대체 경로로 계속 진행할 수 있다."""

    def __init__(self, msg: str, input_tokens: int = 0, output_tokens: int = 0, retryable: bool = False):
        super().__init__(msg)
        self.input_tokens, self.output_tokens, self.retryable = input_tokens, output_tokens, retryable


class FatalLLMError(RuntimeError):
    """인증, 모델명, 요청 형식 오류. 반복해도 해결되지 않으므로 실행을 중단한다."""


class BudgetExceeded(LLMError):
    pass


class Budget:
    """실행 전체의 LLM 호출 수와 시간 한도. 병렬 워커가 공유하므로 잠금으로 보호한다."""

    def __init__(self, settings: Settings):
        self.s, self.calls, self.started = settings, 0, time.time()
        self._lock = threading.Lock()

    def _blocked(self, worker: bool) -> str | None:
        calls = self.s.max_llm_calls - (self.s.reserved_llm_calls if worker else 0)
        seconds = self.s.max_run_seconds - (self.s.reserved_seconds if worker else 0)
        if self.calls >= calls:
            return f"LLM 호출 한도({calls}회)에 도달했습니다."
        if time.time() - self.started >= seconds:
            return f"실행 시간 한도({seconds:.0f}초)에 도달했습니다."
        return None

    def available(self, worker: bool = False) -> bool:
        with self._lock:
            return self._blocked(worker) is None

    def acquire(self, worker: bool = False) -> None:
        with self._lock:
            if reason := self._blocked(worker):
                raise BudgetExceeded(reason)
            self.calls += 1

    def remaining_seconds(self) -> float:
        return max(5.0, self.s.max_run_seconds - (time.time() - self.started))


class LLMClient:
    mode = "live"

    def __init__(self, settings: Settings, budget: Budget):
        self.settings, self.budget = settings, budget
        self.records: list[LLMCallRecord] = []
        self._lock = threading.Lock()

    # --- 공개 인터페이스 ---
    def structured(self, node: str, system: str, payload: dict, schema: type[T], worker: bool = False) -> T:
        return self._call(node, worker, lambda: self._structured(system, payload, schema))

    def chat(self, node: str, messages: list[BaseMessage], tools: list[dict], worker: bool = False) -> AIMessage:
        return self._call(node, worker, lambda: self._chat(messages, tools))

    def usage_for(self, node: str) -> TokenUsage:
        with self._lock:
            mine = [r for r in self.records if r.node == node]
        return TokenUsage(llm_calls=len(mine), input_tokens=sum(r.input_tokens for r in mine),
                          output_tokens=sum(r.output_tokens for r in mine))

    # --- 내부 ---
    def _call(self, node, worker, fn):
        for attempt in range(2):  # 형식 오류만 1회 재시도하며 재시도도 한도에 포함된다
            self.budget.acquire(worker)
            rec = LLMCallRecord(node=node, started_at=time.time(), finished_at=0)
            try:
                value, rec.input_tokens, rec.output_tokens = fn()
                return value
            except LLMError as e:
                rec.ok, rec.error = False, str(e)
                rec.input_tokens, rec.output_tokens = e.input_tokens, e.output_tokens
                if attempt or not e.retryable:
                    raise
            except Exception as e:
                rec.ok, rec.error = False, type(e).__name__
                raise
            finally:
                rec.finished_at = time.time()
                with self._lock:
                    self.records.append(rec)

    def _structured(self, system, payload, schema):
        raise NotImplementedError

    def _chat(self, messages, tools):
        raise NotImplementedError


def to_human(payload: dict) -> HumanMessage:
    return HumanMessage(content=json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str))


class ClaudeLLM(LLMClient):
    def _model(self):
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=self.settings.model, max_tokens=self.settings.max_output_tokens,
            thinking={"type": "adaptive"}, output_config={"effort": self.settings.effort},
            timeout=round(min(self.settings.request_timeout_seconds, self.budget.remaining_seconds())),
            max_retries=1)

    def _invoke(self, runnable, messages):
        import anthropic
        try:
            return runnable.invoke(messages)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError,
                anthropic.BadRequestError) as e:
            raise FatalLLMError(f"Claude API 요청이 거부되었습니다 ({type(e).__name__}): {e.message}") from e
        except anthropic.RateLimitError as e:
            raise LLMError("Claude API 사용량 제한(429)에 걸렸습니다.") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"Claude API 서버 오류 ({e.status_code})") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("Claude API 연결 실패 또는 시간 초과") from e

    @staticmethod
    def _check(msg: AIMessage) -> tuple[int, int]:
        u = msg.usage_metadata or {}
        tin, tout = u.get("input_tokens", 0), u.get("output_tokens", 0)
        stop = (msg.response_metadata or {}).get("stop_reason")
        if stop not in ("end_turn", "tool_use", "stop_sequence"):
            raise LLMError(f"응답이 정상 종료되지 않았습니다: {stop}", tin, tout,
                           retryable=stop == "schema_enforcement_failed")
        return tin, tout

    def _structured(self, system, payload, schema):
        runnable = self._model().with_structured_output(schema, method="json_schema", include_raw=True)
        out = self._invoke(runnable, [SystemMessage(content=system), to_human(payload)])
        tin, tout = self._check(out["raw"])
        if out["parsed"] is None:
            raise LLMError(f"구조화 출력 해석 실패: {out['parsing_error']}", tin, tout, retryable=True)
        return out["parsed"], tin, tout

    def _chat(self, messages, tools):
        msg = self._invoke(self._model().bind_tools(tools), messages)
        return msg, *self._check(msg)


class MockLLM(LLMClient):
    """API 없이 흐름을 검증하는 규칙 기반 대역. 언어모델이 아니며 토큰 사용량은 0이다."""
    mode = "mock"

    def __init__(self, settings, budget, delay: float = 0.0):
        super().__init__(settings, budget)
        self.delay = delay

    def _structured(self, system, payload, schema):
        from core import rules
        time.sleep(self.delay)
        return rules.mock_structured(payload, schema), 0, 0

    def _chat(self, messages, tools):
        from core import rules
        time.sleep(self.delay)
        payload = json.loads(messages[1].content)
        observed = [json.loads(m.content) for m in messages if isinstance(m, ToolMessage)]
        calls = rules.mock_tool_calls(payload, [t["name"] for t in tools], observed)
        return AIMessage(content="", tool_calls=calls), 0, 0


def has_api_key() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def make_llm(mode: str, settings: Settings, delay: float = 0.0) -> LLMClient:
    budget = Budget(settings)
    if mode == "mock":
        return MockLLM(settings, budget, delay)
    if not has_api_key():
        raise FatalLLMError("ANTHROPIC_API_KEY 가 설정되지 않았습니다.")
    return ClaudeLLM(settings, budget)


def list_models() -> list[str]:
    import anthropic
    return [m.id for m in anthropic.Anthropic().models.list()]


