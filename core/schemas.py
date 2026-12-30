"""에이전트 사이를 오가는 모든 구조화 데이터."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from core.config import cost_usd

TaskType = Literal["general", "quality", "descriptive", "relationship", "categorical", "time_series"]
Category = Literal[
    "overview", "missing", "duplicate", "type_mismatch", "label_inconsistency", "outlier",
    "statistic", "distribution", "relationship", "group_difference", "frequency", "trend",
]
Section = Literal["overview", "quality", "statistics", "relationships", "outliers", "additional", "key_findings"]
BodySection = Literal["overview", "quality", "statistics", "relationships", "outliers", "additional"]
Severity = Literal["info", "warning", "critical"]
Scalar = float | int | str | bool | None


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------- LLM 이 작성하는 출력 ----------
class AnalysisTask(Strict):
    task_id: str = Field(description="짧고 고유한 식별자. 예: quality_1")
    task_type: TaskType
    title: str
    objective: str = Field(description="워커에게 주는 구체적 지시")
    target_columns: list[str] = Field(description="프로파일에 실제로 존재하는 열 이름만")
    allowed_tools: list[str]
    expected_output: str


class PlanOutput(Strict):
    rationale: str = Field(description="과제 수와 구성을 이렇게 정한 이유")
    tasks: list[AnalysisTask]


class Finding(Strict):
    category: Category
    statement: str = Field(description="한국어 한두 문장. 숫자는 evidence_keys 가 가리키는 값만 사용")
    columns: list[str]
    evidence_keys: list[str] = Field(description="도구 결과 facts 의 키를 그대로 복사")
    severity: Severity


class WorkerSubmission(Strict):
    findings: list[Finding]
    limitations: list[str]


class TaskVerdict(Strict):
    task_id: str
    acceptable: bool
    issues: list[str]
    rework_instruction: str = Field(description="acceptable 이 true 면 빈 문자열")


class ReviewOutput(Strict):
    verdicts: list[TaskVerdict]


class ReportItem(Finding):
    section: Section


class BodyItem(Finding):
    section: BodySection


class ReportDraft(Strict):
    # 모델이 빠뜨리지 못하도록 핵심 발견을 별도 필수 필드로 둔다
    key_findings: list[Finding] = Field(min_length=1, description="분석 목적에 답하는 핵심 발견 3~5개")
    items: list[BodyItem]
    limitations: list[str]
    next_steps: list[str]


# ---------- 코드가 만드는 기록 ----------
class ChartSpec(BaseModel):
    chart_id: str
    kind: Literal["histogram", "box", "bar", "scatter", "heatmap", "line"]
    title: str
    x_label: str = ""
    y_label: str = ""
    data: dict[str, Any]


class ToolResult(BaseModel):
    """분석 도구 한 번의 결과. facts 는 `지표:대상` 형식의 평면 사전이다."""
    tool: str
    params: dict[str, Any] = {}
    method: str
    variables: list[str]
    criteria: str = ""
    sample_size: int
    facts: dict[str, Scalar]
    charts: list[ChartSpec] = []
    notes: list[str] = []


class ToolCallRecord(BaseModel):
    tool: str
    params: dict[str, Any]
    status: Literal["ok", "error", "denied"]
    message: str = ""
    started_at: float
    finished_at: float


class TokenUsage(BaseModel):
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, o: "TokenUsage") -> "TokenUsage":
        return TokenUsage(llm_calls=self.llm_calls + o.llm_calls,
                          input_tokens=self.input_tokens + o.input_tokens,
                          output_tokens=self.output_tokens + o.output_tokens)


class LLMCallRecord(BaseModel):
    node: str
    input_tokens: int = 0
    output_tokens: int = 0
    started_at: float
    finished_at: float
    ok: bool = True
    error: str = ""


class WorkerResult(BaseModel):
    task_id: str
    analysis_type: TaskType
    attempt: int = 0
    executed_tools: list[str] = []
    statistical_results: list[ToolResult] = []
    findings: list[Finding] = []
    chart_data: list[ChartSpec] = []
    limitations: list[str] = []
    errors: list[str] = []
    tool_calls: list[ToolCallRecord] = []
    token_usage: TokenUsage = TokenUsage()
    started_at: float
    finished_at: float

    def facts(self) -> dict[str, Scalar]:
        merged: dict[str, Scalar] = {}
        for r in self.statistical_results:
            merged.update(r.facts)
        return merged

    def used_tool_calls(self) -> int:
        return sum(c.status != "denied" for c in self.tool_calls)


class ReviewRecord(BaseModel):
    task_id: str
    attempt: int
    rule_issues: list[str] = []
    llm_issues: list[str] = []
    notes: list[str] = []
    decision: Literal["accepted", "rework", "accepted_with_issues"]
    rework_instruction: str = ""
    dropped_findings: list[str] = []


class NodeSpan(BaseModel):
    """타임라인용 실제 실행 구간."""
    node: str
    label: str
    started_at: float
    finished_at: float


class CheckedItem(ReportItem):
    """코드로 숫자와 근거를 대조한 보고서 항목."""
    grounded: bool
    problems: list[str] = []
    numbers_total: int = 0
    numbers_matched: int = 0
    uncited_numbers: list[str] = []


class FinalReport(BaseModel):
    items: list[CheckedItem]
    limitations: list[str]
    next_steps: list[str]
    generated_by: Literal["llm", "rules"] = "llm"


class RunRecord(BaseModel):
    """한 번의 실행 전체. 데모 저장과 비교 실험의 공통 형식."""
    architecture: Literal["multi", "single"]
    mode: Literal["live", "mock"]
    model: str
    dataset: str
    goal: str
    created_at: str
    profile: dict[str, Any]
    plan_rationale: str = ""
    tasks: list[AnalysisTask] = []
    results: list[WorkerResult] = []
    reviews: list[ReviewRecord] = []
    spans: list[NodeSpan] = []
    report: FinalReport
    llm_calls: list[LLMCallRecord] = []
    errors: list[str] = []
    started_at: float
    finished_at: float

    @property
    def usage(self) -> TokenUsage:
        return TokenUsage(llm_calls=len(self.llm_calls),
                          input_tokens=sum(c.input_tokens for c in self.llm_calls),
                          output_tokens=sum(c.output_tokens for c in self.llm_calls))

    @property
    def cost_usd(self) -> float | None:
        if self.mode != "live":
            return None
        costs = [cost_usd(self.model, c.input_tokens, c.output_tokens) for c in self.llm_calls]
        return None if None in costs else sum(costs)

    def tool_calls_by_task(self) -> dict[str, list[int]]:
        """과제별로 시도마다 사용한 도구 호출 수. 예: {"quality_1": [3, 2]}"""
        out: dict[str, list[int]] = {}
        for r in sorted(self.results, key=lambda r: r.attempt):
            out.setdefault(r.task_id, []).append(r.used_tool_calls())
        return out

    @property
    def tool_call_count(self) -> int:
        """재작업을 포함한 전체 호출 수. 단일 에이전트의 예산이 된다."""
        return sum(r.used_tool_calls() for r in self.results)

    def tool_facts(self) -> dict[str, Scalar]:
        merged: dict[str, Scalar] = {}
        for r in self.results:
            merged.update(r.facts())
        return merged

    def latest_results(self) -> list[WorkerResult]:
        return latest_results(self.results)


def latest_results(results: list[WorkerResult]) -> list[WorkerResult]:
    """과제별 최신 시도만 남긴다. 재작업이 오류로 끝났으면 이전 시도를 유지한다."""
    best: dict[str, WorkerResult] = {}
    for r in sorted(results, key=lambda r: r.attempt):
        if r.task_id not in best or r.findings or not best[r.task_id].findings:
            best[r.task_id] = r
    return list(best.values())
