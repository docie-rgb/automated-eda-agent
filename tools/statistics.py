"""기술통계, 분포, 범주형 분석."""
from __future__ import annotations

import numpy as np

from core.schemas import ChartSpec, ToolResult
from tools.profiling import Dataset, num
from tools.quality import box_chart


def describe_numeric(ds: Dataset, columns: list[str]) -> ToolResult:
    facts, sizes = {}, []
    for c in columns:
        s = ds.clean[c].dropna()
        if s.empty:
            continue
        sizes.append(len(s))
        q25, q50, q75 = s.quantile([0.25, 0.5, 0.75])
        for k, v in {"n": len(s), "mean": s.mean(), "median": q50, "std": s.std(), "min": s.min(),
                     "q25": q25, "q75": q75, "max": s.max()}.items():
            facts[f"{k}:{c}"] = num(v)
    if not sizes:
        raise ValueError("숫자 값이 없습니다.")
    return ToolResult(tool="describe_numeric", params={"columns": columns}, method="기술통계(표준편차 ddof=1)",
                      variables=columns, criteria="결측 및 변환 불가 값 제외", sample_size=min(sizes), facts=facts)


def analyze_distribution(ds: Dataset, columns: list[str]) -> ToolResult:
    facts, charts, sizes = {}, [], []
    for c in columns:
        s = ds.clean[c].dropna()
        if len(s) < 3:
            continue
        sizes.append(len(s))
        constant = s.nunique() == 1
        facts[f"n:{c}"] = len(s)
        facts[f"skewness:{c}"] = None if constant else num(s.skew())
        facts[f"kurtosis:{c}"] = None if constant or len(s) < 4 else num(s.kurt())
        facts[f"mean:{c}"], facts[f"median:{c}"] = num(s.mean()), num(s.median())
        counts, edges = np.histogram(s, bins=min(30, max(5, int(np.ceil(np.log2(len(s)) + 1)))))
        charts.append(ChartSpec(chart_id=f"hist:{c}", kind="histogram", title=f"{c} 분포", x_label=c, y_label="행 수",
                                data={"counts": counts.tolist(), "edges": [num(e) for e in edges]}))
        q1, q3 = s.quantile([0.25, 0.75])
        charts.append(box_chart(c, s, q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)))
    if not sizes:
        raise ValueError("분포를 계산할 숫자 값이 부족합니다.")
    return ToolResult(tool="analyze_distribution", params={"columns": columns},
                      method="왜도/초과첨도, 히스토그램(Sturges 구간), 박스플롯", variables=columns,
                      criteria="결측 제외", sample_size=min(sizes), facts=facts, charts=charts)


def analyze_categorical(ds: Dataset, columns: list[str]) -> ToolResult:
    facts, charts, sizes = {}, [], []
    for c in columns:
        s = ds.clean[c].dropna()
        if s.empty:
            continue
        sizes.append(len(s))
        vc = s.value_counts()
        facts[f"category_count:{c}"] = len(vc)
        for label, count in vc.head(10).items():
            facts[f"freq:{c}={label}"] = int(count)
            facts[f"freq_pct:{c}={label}"] = num(100 * count / len(s))
        charts.append(ChartSpec(chart_id=f"freq:{c}", kind="bar", title=f"{c} 빈도(상위 {min(10, len(vc))}개)",
                                x_label="행 수", y_label=c,
                                data={"labels": [str(k) for k in vc.head(10).index],
                                      "values": [int(v) for v in vc.head(10)]}))
    if not sizes:
        raise ValueError("범주 값이 없습니다.")
    return ToolResult(tool="analyze_categorical", params={"columns": columns}, method="빈도와 구성비",
                      variables=columns, criteria="앞뒤 공백 제거, 결측 제외, 상위 10개 범주",
                      sample_size=min(sizes), facts=facts, charts=charts)
