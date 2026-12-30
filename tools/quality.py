"""데이터 품질: 결측, 중복, 자료형 불일치, 표기 불일치, 이상치."""
from __future__ import annotations

from core.schemas import ChartSpec, ToolResult
from tools.profiling import Dataset, num


def label_variants(ds: Dataset, col: str) -> int:
    """대소문자/공백만 다른 표기로 적힌 행 수(그룹별 최빈 표기를 제외)."""
    s = ds.raw[col].dropna().astype(str)
    if s.empty:
        return 0
    key = s.str.strip().str.casefold()
    return int(sum(len(g) - g.value_counts().iloc[0] for _, g in s.groupby(key) if g.nunique() > 1))


def check_quality(ds: Dataset, columns: list[str]) -> ToolResult:
    df, n = ds.raw, len(ds.raw)
    facts = {"row_count": n, "duplicate_rows": int(df.duplicated().sum())}
    facts["duplicate_pct"] = num(100 * facts["duplicate_rows"] / n)
    missing = {}
    for c in columns:
        m = int(df[c].isna().sum())
        missing[c] = m
        facts[f"missing_count:{c}"] = m
        facts[f"missing_pct:{c}"] = num(100 * m / n)
        if ds.kinds[c] in ("numeric", "datetime"):
            facts[f"type_mismatch_count:{c}"] = ds.unparsed_count(c)
        if ds.kinds[c] == "categorical":
            facts[f"label_variant_count:{c}"] = label_variants(ds, c)
        if ds.kinds[c] == "id":
            facts[f"duplicate_id_count:{c}"] = int(df[c].dropna().duplicated().sum())
    charts = []
    if any(missing.values()):
        shown = dict(sorted(((k, v) for k, v in missing.items() if v), key=lambda kv: -kv[1])[:20])
        charts.append(ChartSpec(chart_id="missing", kind="bar", title="열별 결측치 수",
                                x_label="결측 행 수", y_label="열",
                                data={"labels": list(shown), "values": list(shown.values())}))
    return ToolResult(tool="check_quality", params={"columns": columns},
                      method="결측 수, 완전 중복 행, 유형 변환 실패 값, 대소문자/공백 표기 차이 집계",
                      variables=columns, criteria="중복은 모든 열이 같은 행(첫 행 제외)",
                      sample_size=n, facts=facts, charts=charts)


def detect_outliers(ds: Dataset, columns: list[str], method: str = "iqr", threshold: float = 1.5) -> ToolResult:
    facts, charts, sizes = {}, [], []
    tag = f"{method}{threshold:g}"
    for c in columns:
        s = ds.clean[c].dropna()
        if len(s) < 4:
            continue
        sizes.append(len(s))
        if method == "iqr":
            q1, q3 = s.quantile([0.25, 0.75])
            low, high = q1 - threshold * (q3 - q1), q3 + threshold * (q3 - q1)
        else:
            low, high = s.mean() - threshold * s.std(), s.mean() + threshold * s.std()
        out = s[(s < low) | (s > high)]
        facts[f"outlier_count_{tag}:{c}"] = len(out)
        facts[f"outlier_pct_{tag}:{c}"] = num(100 * len(out) / len(s))
        facts[f"outlier_low_bound_{tag}:{c}"] = num(low)
        facts[f"outlier_high_bound_{tag}:{c}"] = num(high)
        if len(out):
            facts[f"outlier_min_{tag}:{c}"] = num(out.min())
            facts[f"outlier_max_{tag}:{c}"] = num(out.max())
        charts.append(box_chart(c, s, low, high))
    if not sizes:
        raise ValueError("이상치를 계산할 수 있는 숫자 값이 4개 미만입니다.")
    rule = (f"Q1-{threshold:g}×IQR 미만 또는 Q3+{threshold:g}×IQR 초과" if method == "iqr"
            else f"평균 ± {threshold:g}×표준편차 밖")
    return ToolResult(tool="detect_outliers", params={"columns": columns, "method": method, "threshold": threshold},
                      method="IQR 규칙" if method == "iqr" else "z-score 규칙", variables=columns, criteria=rule,
                      sample_size=min(sizes), facts=facts, charts=charts,
                      notes=["통계적 기준을 벗어난 값이며 오류로 확정된 값이 아닙니다."])


def box_chart(col: str, s, low: float, high: float) -> ChartSpec:
    inside = s[(s >= low) & (s <= high)]
    out = s[(s < low) | (s > high)]
    q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
    return ChartSpec(chart_id=f"box:{col}", kind="box", title=f"{col} 박스플롯", x_label=col,
                     data={"q1": num(q1), "median": num(med), "q3": num(q3),
                           "low": num(inside.min()), "high": num(inside.max()),
                           "outliers": [num(v) for v in out.sort_values().tolist()[:200]]})
