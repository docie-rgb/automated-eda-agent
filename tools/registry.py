"""도구 등록부. 새 분석 도구는 여기에 한 줄 추가하면 모든 에이전트가 쓸 수 있다."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from core.schemas import ToolCallRecord, ToolResult
from tools import profiling, quality, relationships, statistics, time_series
from tools.profiling import Dataset


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Columns(Args):
    columns: list[str] = Field(min_length=1, description="분석할 열 이름")


class OutlierArgs(Columns):
    method: Literal["iqr", "zscore"] = "iqr"
    threshold: float = Field(1.5, gt=0, le=10, description="iqr 배수(보통 1.5) 또는 z 기준(보통 3)")


class CorrArgs(Columns):
    method: Literal["pearson", "spearman"] = "pearson"


class GroupArgs(Args):
    group_column: str = Field(description="범주형 열")
    value_column: str = Field(description="숫자형 열")


class TimeArgs(Args):
    date_column: str
    value_column: str = Field(description="숫자형 열")
    frequency: Literal["auto", "day", "week", "month", "quarter", "year"] = "auto"
    aggregation: Literal["mean", "sum"] = "mean"
    group_column: str | None = Field(None, description="지정하면 집단별 추세를 계산")


NUM, CAT, DATE = ("numeric",), ("categorical", "boolean"), ("datetime",)


@dataclass(frozen=True)
class ToolDef:
    func: Callable[..., ToolResult]
    args: type[Args]
    description: str
    column_kinds: dict[str, tuple[str, ...] | None]  # 인자별 허용 변수 유형 (None = 모두)


TOOLS: dict[str, ToolDef] = {
    "profile_data": ToolDef(profiling.profile_data, Columns, "열별 유형, 고유값 수, 결측 수를 반환한다.", {"columns": None}),
    "check_quality": ToolDef(quality.check_quality, Columns,
                             "결측, 중복 행, 자료형 불일치, 범주 표기 불일치를 센다.", {"columns": None}),
    "describe_numeric": ToolDef(statistics.describe_numeric, Columns,
                                "숫자형 열의 평균, 중앙값, 표준편차, 최소/최대, 사분위수.", {"columns": NUM}),
    "analyze_distribution": ToolDef(statistics.analyze_distribution, Columns,
                                    "숫자형 열의 왜도, 첨도, 히스토그램과 박스플롯.", {"columns": NUM}),
    "detect_outliers": ToolDef(quality.detect_outliers, OutlierArgs,
                               "IQR 또는 z-score 기준을 벗어난 값의 수와 경계.", {"columns": NUM}),
    "analyze_correlation": ToolDef(relationships.analyze_correlation, CorrArgs,
                                   "숫자형 열 2~12개의 쌍별 상관계수, p값, 산점도.", {"columns": NUM}),
    "analyze_categorical": ToolDef(statistics.analyze_categorical, Columns, "범주형 열의 빈도와 구성비.", {"columns": CAT}),
    "compare_groups": ToolDef(relationships.compare_groups, GroupArgs,
                              "범주형 열의 집단별로 숫자형 열 하나를 비교한다.",
                              {"group_column": CAT, "value_column": NUM}),
    "analyze_time_series": ToolDef(time_series.analyze_time_series, TimeArgs,
                                   "날짜 기준 기간별 집계와 선형 추세. group_column 으로 집단별 추세.",
                                   {"date_column": DATE, "value_column": NUM, "group_column": CAT}),
}

# 과제 유형별로 허용할 수 있는 도구. 계획이 이 범위를 넘겨도 코드가 잘라낸다.
TASK_TOOLS: dict[str, list[str]] = {
    "general": list(TOOLS),
    "quality": ["profile_data", "check_quality", "detect_outliers"],
    "descriptive": ["describe_numeric", "analyze_distribution", "detect_outliers"],
    "relationship": ["analyze_correlation", "compare_groups"],
    "categorical": ["analyze_categorical", "compare_groups"],
    "time_series": ["analyze_time_series"],
}


def applicable_tools(kinds: dict[str, str], columns: list[str]) -> list[str]:
    """주어진 열에 필요한 변수 유형이 있는 도구만 고른다. 날짜 열이 없으면 시계열은 빠진다."""
    have = [kinds[c] for c in columns if c in kinds]
    n_num = sum(k in NUM for k in have)
    has_cat, has_date = any(k in CAT for k in have), any(k in DATE for k in have)
    ok = {"profile_data": bool(have), "check_quality": bool(have), "describe_numeric": n_num > 0,
          "analyze_distribution": n_num > 0, "detect_outliers": n_num > 0, "analyze_correlation": n_num >= 2,
          "analyze_categorical": has_cat, "compare_groups": has_cat and n_num > 0,
          "analyze_time_series": has_date and n_num > 0}
    return [t for t in TOOLS if ok[t]]


class ToolSession:
    """한 에이전트의 도구 사용 창구. 도구, 열, 호출 횟수 제한을 코드로 강제한다."""

    def __init__(self, ds: Dataset, allowed_tools: list[str], allowed_columns: list[str], max_calls: int):
        self.ds, self.max_calls = ds, max_calls
        self.allowed_tools = [t for t in allowed_tools if t in TOOLS]
        self.allowed_columns = set(allowed_columns)
        self.results: list[ToolResult] = []
        self.records: list[ToolCallRecord] = []

    @property
    def used(self) -> int:
        return sum(r.status != "denied" for r in self.records)

    @property
    def remaining(self) -> int:
        return self.max_calls - self.used

    def schemas(self) -> list[dict]:
        return [{"name": t, "description": TOOLS[t].description, "input_schema": TOOLS[t].args.model_json_schema()}
                for t in self.allowed_tools]

    def execute(self, name: str, params: dict) -> tuple[bool, ToolResult | str]:
        start = time.time()

        def finish(status, message="", result=None):
            self.records.append(ToolCallRecord(tool=name, params=params, status=status, message=message,
                                               started_at=start, finished_at=time.time()))
            return status == "ok", result if result is not None else message

        if self.remaining <= 0:
            return finish("denied", f"도구 호출 한도 {self.max_calls}회를 모두 사용했습니다. 지금까지의 결과로 제출하세요.")
        if name not in self.allowed_tools:
            return finish("denied", f"허용되지 않은 도구입니다: {name}")
        tool = TOOLS[name]
        try:
            args = tool.args.model_validate(params).model_dump()
            self._check_columns(tool, args)
            result = tool.func(self.ds, **args)
        except ValidationError as e:
            return finish("error", f"인자 오류: {e.errors(include_url=False, include_input=False)}")
        except Exception as e:  # 도구 하나의 실패가 워커 전체를 중단시키지 않게 한다
            return finish("error", f"{type(e).__name__}: {e}")
        result.facts[f"sample_size:{name}:{'+'.join(result.variables)}"] = result.sample_size
        self.results.append(result)
        return finish("ok", result=result)

    def _check_columns(self, tool: ToolDef, args: dict):
        for arg, kinds in tool.column_kinds.items():
            value = args.get(arg)
            for col in (value if isinstance(value, list) else [value] if value else []):
                if col not in self.ds.kinds:
                    raise ValueError(f"존재하지 않는 열입니다: {col}")
                if col not in self.allowed_columns:
                    raise ValueError(f"이 과제에 할당되지 않은 열입니다: {col}")
                if kinds and self.ds.kinds[col] not in kinds:
                    raise ValueError(f"{col} 열은 {self.ds.kinds[col]} 유형이라 이 도구에 쓸 수 없습니다.")
