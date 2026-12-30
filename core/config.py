"""모든 실행 한도와 모델 설정을 관리하는 단일 지점.

기본값은 이 파일에서, 배포별 값은 `EDA_` 환경변수로 바꾼다.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, fields

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    # 모델
    model: str = "claude-haiku-5-5"
    effort: str = "medium"
    max_output_tokens: int = 16000
    request_timeout_seconds: float = 120.0
    # 에이전트 한도
    max_tasks: int = 5
    max_tool_calls_per_worker: int = 4
    max_rework_per_task: int = 1
    max_llm_turns_per_worker: int = 4
    max_llm_calls: int = 40
    reserved_llm_calls: int = 3  # 점검/종합용으로 워커가 쓸 수 없는 호출
    max_run_seconds: float = 300.0
    reserved_seconds: float = 45.0  # 종합용으로 워커가 쓸 수 없는 시간
    max_parallel_workers: int = 5
    # 입력 한도
    max_file_mb: int = 10
    max_rows: int = 50_000
    max_columns: int = 100
    # 공개 데모 사용량
    session_run_limit: int = 3
    daily_run_limit: int = 30

    @classmethod
    def from_env(cls) -> "Settings":
        kwargs = {}
        for f in fields(cls):
            raw = os.getenv(f"EDA_{f.name.upper()}")
            if raw:
                kwargs[f.name] = type(f.default)(raw)
        return cls(**kwargs)


# USD / 1M 토큰 (입력, 출력). Anthropic 공개 단가, 2026-12-10 기준.
# 단가가 바뀌면 여기만 고친다. 목록에 없는 모델의 비용은 None 으로 보고한다.
PRICING: dict[str, tuple[float, float]] = {
    "claude-opus-5-6": (4.0, 20.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-6": (2.0, 10.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}


# 입력이 기준을 넘는 호출에만 적용되는 단가: (기준 토큰, 입력, 출력)
LONG_PROMPT_PRICING: dict[str, tuple[int, float, float]] = {"claude-haiku-5-5": (100_000, 0.50, 2.50)}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """LLM 호출 한 번의 비용. 긴 입력 단가가 있으므로 합계가 아닌 호출별로 계산한다."""
    if model not in PRICING:
        return None
    price_in, price_out = PRICING[model]
    if model in LONG_PROMPT_PRICING and input_tokens > LONG_PROMPT_PRICING[model][0]:
        _, price_in, price_out = LONG_PROMPT_PRICING[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000
