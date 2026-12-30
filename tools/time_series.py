"""기간별 변화와 선형 추세."""
from __future__ import annotations

import numpy as np
from scipy import stats

from core.schemas import ChartSpec, ToolResult
from tools.profiling import Dataset, num

FREQ = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}
MAX_PERIOD_FACTS = 24


def _auto_freq(days: int) -> str:
    return "day" if days <= 45 else "week" if days <= 180 else "month" if days <= 365 * 4 else "year"


def analyze_time_series(ds: Dataset, date_column: str, value_column: str, frequency: str = "auto",
                        aggregation: str = "mean", group_column: str | None = None) -> ToolResult:
    cols = [date_column, value_column] + ([group_column] if group_column else [])
    d = ds.clean[cols].dropna()
    if len(d) < 3:
        raise ValueError("날짜와 값이 모두 있는 행이 3개 미만입니다.")
    if frequency == "auto":
        frequency = _auto_freq((d[date_column].max() - d[date_column].min()).days)
    d = d.assign(_p=d[date_column].dt.to_period(FREQ[frequency]))
    tag = f"{aggregation}:{value_column}@{frequency}"
    facts, series = {}, []

    def add(label: str | None, part):
        ts = part.groupby("_p")[value_column].agg(aggregation).sort_index()
        if len(ts) < 3:
            return
        suffix = f"|{group_column}={label}" if label is not None else ""
        x = np.array([p.ordinal for p in ts.index], dtype=float)
        fit = stats.linregress(x - x[0], ts.to_numpy(dtype=float))
        name = f"{tag}{suffix}"
        facts[f"ts_periods:{name}"] = len(ts)
        facts[f"ts_first:{name}"], facts[f"ts_last:{name}"] = num(ts.iloc[0]), num(ts.iloc[-1])
        facts[f"ts_slope_per_period:{name}"] = num(fit.slope)
        facts[f"ts_trend_r2:{name}"], facts[f"ts_trend_p:{name}"] = num(fit.rvalue ** 2), num(fit.pvalue)
        if ts.iloc[0]:
            facts[f"ts_change_pct:{name}"] = num(100 * (ts.iloc[-1] - ts.iloc[0]) / abs(ts.iloc[0]))
        facts[f"ts_peak_period:{name}"], facts[f"ts_peak_value:{name}"] = str(ts.idxmax()), num(ts.max())
        if label is None and len(ts) <= MAX_PERIOD_FACTS:
            facts.update({f"ts_value:{name}:{p}": num(v) for p, v in ts.items()})
        series.append({"name": str(label) if label is not None else value_column,
                       "x": [str(p.start_time.date()) for p in ts.index], "y": [num(v) for v in ts]})

    if group_column:
        for g in d[group_column].value_counts().head(6).index:
            add(g, d[d[group_column] == g])
    else:
        add(None, d)
    if not series:
        raise ValueError("추세를 계산하려면 기간이 3개 이상 필요합니다.")
    agg_ko = {"mean": "평균", "sum": "합계"}[aggregation]
    title = f"{value_column} 기간별 {agg_ko}" + (f" ({group_column}별)" if group_column else "")
    return ToolResult(
        tool="analyze_time_series",
        params={"date_column": date_column, "value_column": value_column, "frequency": frequency,
                "aggregation": aggregation, "group_column": group_column},
        method=f"{frequency} 단위 {agg_ko} 집계 후 기간 순번에 대한 선형회귀", variables=cols,
        criteria="결측 제외, 집단은 상위 6개", sample_size=len(d), facts=facts,
        charts=[ChartSpec(chart_id=f"ts:{tag}|{group_column or ''}", kind="line", title=title, x_label=date_column,
                          y_label=f"{value_column} {agg_ko}", data={"series": series})],
        notes=["계절성을 분리하지 않은 단순 선형 추세입니다.", "처음과 마지막 기간은 일부 날짜만 포함할 수 있습니다."])
