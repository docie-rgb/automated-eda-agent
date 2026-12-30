"""변수 간 관계: 상관, 집단 비교."""
from __future__ import annotations

from itertools import combinations

from scipy import stats

from core.schemas import ChartSpec, ToolResult
from tools.profiling import Dataset, num

MAX_CORR_COLUMNS = 12


def analyze_correlation(ds: Dataset, columns: list[str], method: str = "pearson") -> ToolResult:
    if not 2 <= len(columns) <= MAX_CORR_COLUMNS:
        raise ValueError(f"상관 분석에는 숫자형 열이 2~{MAX_CORR_COLUMNS}개 필요합니다.")
    func = stats.pearsonr if method == "pearson" else stats.spearmanr
    facts, sizes, best = {}, [], None
    matrix = {c: {c: 1.0} for c in columns}
    for a, b in combinations(columns, 2):
        pair = ds.clean[[a, b]].dropna()
        if len(pair) < 3 or pair[a].nunique() < 2 or pair[b].nunique() < 2:
            continue
        r, p = func(pair[a], pair[b])
        a1, b1 = sorted((a, b))
        facts[f"corr_{method}:{a1}~{b1}"] = num(r)
        facts[f"corr_{method}_p:{a1}~{b1}"] = num(p)
        facts[f"corr_{method}_n:{a1}~{b1}"] = len(pair)
        matrix[a][b] = matrix[b][a] = num(r)
        sizes.append(len(pair))
        if best is None or abs(r) > abs(best[2]):
            best = (a, b, r)
    if best is None:
        raise ValueError("상관을 계산할 수 있는 열 쌍이 없습니다.")
    a, b, _ = best
    pts = ds.clean[[a, b]].dropna()
    pts = pts.sample(min(500, len(pts)), random_state=0)
    charts = [
        ChartSpec(chart_id=f"corr:{method}", kind="heatmap", title=f"상관계수 행렬 ({method})",
                  data={"labels": columns, "z": [[matrix[r].get(c) for c in columns] for r in columns]}),
        ChartSpec(chart_id=f"scatter:{a}~{b}", kind="scatter", title=f"{a} 와 {b} (표본 {len(pts)}행)",
                  x_label=a, y_label=b, data={"x": [num(v) for v in pts[a]], "y": [num(v) for v in pts[b]]}),
    ]
    return ToolResult(tool="analyze_correlation", params={"columns": columns, "method": method},
                      method=f"{method} 상관계수와 양측 p값", variables=columns, criteria="쌍별 결측 제외",
                      sample_size=min(sizes), facts=facts, charts=charts,
                      notes=["상관은 인과관계를 뜻하지 않습니다.", "다중비교 보정은 적용하지 않았습니다."])


def compare_groups(ds: Dataset, group_column: str, value_column: str) -> ToolResult:
    d = ds.clean[[group_column, value_column]].dropna()
    top = d[group_column].value_counts().head(10).index
    groups = {g: d.loc[d[group_column] == g, value_column] for g in top}
    usable = [g for g in groups.values() if len(g) >= 2]
    if len(usable) < 2:
        raise ValueError("비교하려면 2행 이상인 집단이 2개 이상 필요합니다.")
    facts = {}
    tag = f"{value_column}|{group_column}"
    for g, v in groups.items():
        facts[f"group_n:{tag}={g}"] = len(v)
        facts[f"group_mean:{tag}={g}"] = num(v.mean())
        facts[f"group_median:{tag}={g}"] = num(v.median())
    if d[value_column].nunique() > 1:
        h, p = stats.kruskal(*usable)
        allv = d[d[group_column].isin(top)][value_column]
        ss_total = ((allv - allv.mean()) ** 2).sum()
        ss_between = sum(len(v) * (v.mean() - allv.mean()) ** 2 for v in groups.values())
        facts[f"kruskal_h:{tag}"], facts[f"kruskal_p:{tag}"] = num(h), num(p)
        facts[f"eta_squared:{tag}"] = num(ss_between / ss_total)
    order = sorted(groups, key=lambda g: -groups[g].mean())
    chart = ChartSpec(chart_id=f"group:{tag}", kind="bar", title=f"{group_column}별 {value_column} 평균",
                      x_label=f"{value_column} 평균", y_label=group_column,
                      data={"labels": [str(g) for g in order], "values": [num(groups[g].mean()) for g in order]})
    return ToolResult(tool="compare_groups", params={"group_column": group_column, "value_column": value_column},
                      method="집단별 평균/중앙값, Kruskal-Wallis 검정, 에타제곱", variables=[group_column, value_column],
                      criteria="상위 10개 집단, 결측 제외", sample_size=len(d), facts=facts, charts=[chart],
                      notes=["집단 차이는 인과관계를 뜻하지 않습니다."])
