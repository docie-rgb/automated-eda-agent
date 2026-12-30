"""LangGraph State 와 실행 컨텍스트."""
from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, TypedDict

from core.config import Settings
from core.llm import LLMClient
from core.schemas import AnalysisTask, FinalReport, Finding, NodeSpan, ReviewRecord, WorkerResult
from tools.profiling import Dataset


class WorkOrder(TypedDict):
    """Send 로 워커 하나에 전달하는 전부. 다른 과제나 전체 계획은 포함하지 않는다."""
    task: AnalysisTask
    attempt: int
    instruction: str
    previous: WorkerResult | None  # 재작업이면 이전 시도의 제출물과 계산 결과


class EDAState(TypedDict, total=False):
    goal: str
    profile: dict
    plan_rationale: str
    tasks: list[AnalysisTask]
    results: Annotated[list[WorkerResult], operator.add]  # 병렬 워커의 결과 누적
    reviews: Annotated[list[ReviewRecord], operator.add]
    accepted: Annotated[dict[str, list[Finding]], operator.or_]  # 과제별 검증 통과 발견사항
    rework: list[WorkOrder]
    spans: Annotated[list[NodeSpan], operator.add]
    errors: Annotated[list[str], operator.add]
    report: FinalReport


@dataclass
class RunContext:
    """State 에 넣지 않는 공유 자원. 원본 데이터가 State 나 프롬프트로 새지 않게 분리한다."""
    dataset: Dataset
    llm: LLMClient
    settings: Settings
