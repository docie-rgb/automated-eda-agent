"""실제 API 실행의 허용 여부와 사용량 제한.

core/config.py 는 실험 규약으로 고정되어 있으므로 데모에만 필요한 설정은 여기서 관리한다.
"""
from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date

from core.config import Settings, cost_usd
from core.llm import has_api_key

# 환경변수를 잘못 적어도 넘을 수 없는 상한
MAX_SESSION_RUNS, MAX_DAILY_RUNS, MAX_DAILY_COST = 5, 50, 2.0
RESERVE_USD = 0.02  # 실행 중에 먼저 잡아 두는 금액. 본 실험의 회당 최대는 0.016 이다.

COST_NOTICE = ("**비용이 발생합니다.** Claude API 요금이 이 앱의 API 키 소유자에게 청구됩니다. "
               "본 실험(Haiku 5.5)에서는 회당 평균 0.008~0.014달러였습니다.")
DATA_NOTICE = ("**데이터 일부가 외부로 전송됩니다.** 분석 목적, 열 이름, 요약 통계, 최솟값과 최댓값, 범주 이름과 빈도, 기간별 집계를 "
               "Anthropic의 Claude API로 보냅니다. 실제 값이 포함될 수 있으니 개인정보나 기밀 데이터는 사용하지 마세요.")


@dataclass(frozen=True)
class Limits:
    session_runs: int
    daily_runs: int
    daily_cost: float

    @classmethod
    def load(cls, settings: Settings) -> "Limits":
        try:
            cost = float(os.getenv("EDA_DAILY_COST_LIMIT_USD") or 0.5)
        except ValueError:
            cost = 0.0  # 읽을 수 없는 값이면 실행을 막는다
        return cls(min(settings.session_run_limit, MAX_SESSION_RUNS), min(settings.daily_run_limit, MAX_DAILY_RUNS),
                   cost if 0 <= cost <= MAX_DAILY_COST else MAX_DAILY_COST if cost > 0 else 0.0)


def live_block_reason(settings: Settings) -> str | None:
    """실제 실행을 쓸 수 없는 이유. 키만 등록한 상태로 공개되지 않도록 따로 켜야 한다."""
    if not has_api_key():
        return "API 키가 없어 모의 LLM만 사용할 수 있습니다."
    if os.getenv("EDA_ENABLE_LIVE", "").strip().lower() not in ("1", "true", "yes"):
        return "실제 실행이 꺼져 있습니다. 운영자가 EDA_ENABLE_LIVE=true 를 설정해야 사용할 수 있습니다."
    if cost_usd(settings.model, 0, 0) is None:
        return f"{settings.model}의 단가를 알 수 없어 비용을 제한할 수 없으므로 실제 실행을 막았습니다."
    return None


class LiveGuard:
    """서버 전체가 공유하는 하루 사용량. 한 번에 하나만 실행한다. 서버를 다시 시작하면 초기화된다."""

    def __init__(self):
        self._lock, self._day, self._runs, self._spent, self._busy = threading.Lock(), date.today(), 0, 0.0, False

    def _roll(self):
        if self._day != date.today():
            self._day, self._runs, self._spent = date.today(), 0, 0.0

    def refusal(self, limits: Limits) -> str | None:
        with self._lock:
            return self._refusal(limits)

    def _refusal(self, limits: Limits) -> str | None:
        self._roll()
        if self._runs >= limits.daily_runs or self._spent + RESERVE_USD > limits.daily_cost:
            return "오늘의 실제 실행 한도에 도달했습니다. 저장된 결과나 모의 LLM을 이용해 주세요."
        return "다른 사용자의 분석이 실행 중입니다. 잠시 후 다시 시도해 주세요." if self._busy else None

    @contextmanager
    def run(self, limits: Limits):
        """실행 횟수와 예약 금액을 먼저 차감한다. 중간에 끊기면 예약 금액을 돌려주지 않는다."""
        with self._lock:
            if reason := self._refusal(limits):
                raise PermissionError(reason)
            self._runs, self._spent, self._busy = self._runs + 1, self._spent + RESERVE_USD, True
        try:
            yield self
        finally:
            with self._lock:
                self._busy = False

    def settle(self, cost: float | None) -> None:
        """예약 금액을 실제 비용으로 바꾼다."""
        with self._lock:
            self._spent += (RESERVE_USD if cost is None else cost) - RESERVE_USD
