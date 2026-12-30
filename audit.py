"""본 실험 결과의 사후 감사. 고정된 채점(core/metrics.py)을 바꾸지 않고, 그 채점이 놓치거나 잘못 센 것을 따로 기록한다.

결과를 본 뒤에 만든 탐색적 분석이므로 본 지표와 구분해서 읽어야 한다. API 를 호출하지 않는다.
제출용 확정 결과(results/final) 전용이다. 지적된 문장을 하나씩 대조해 만든 규칙이라 다른 실행에는 쓸 수 없다.
사용법: python audit.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

from compare import ROOT, load_inputs, load_sample
from core.schemas import RunRecord

FINAL = ROOT / "results" / "final"
TRACE, VERIFIER, META = "내용은 맞음, 근거 인용 누락", "검증기 오탐", "분석 내용이 아닌 문장"
PAIR = {"income", "monthly_spending"}


def raw_checks() -> dict:
    """지적된 문장의 숫자를 원본 데이터에서 다시 계산한다."""
    d = {e["name"]: load_sample(e) for e in load_inputs()}
    b, c = d["dataset_b"], d["dataset_c"]
    visits, pair = pd.to_numeric(b["visits"], errors="coerce"), b[["income", "monthly_spending"]].dropna()
    q1, q3 = b["income"].quantile([0.25, 0.75])
    s1, s3 = b["monthly_spending"].quantile([0.25, 0.75])
    typical = pair[pair["monthly_spending"] <= s3 + 1.5 * (s3 - s1)]
    return {"unique_customers": int(b["customer_id"].nunique()), "visits_min": float(visits.min()), "visits_max": float(visits.max()),
            "income_outlier_pct": float((b["income"] > q3 + 1.5 * (q3 - q1)).mean() * 100),
            "spearman": float(stats.spearmanr(*pair.T.values)[0]), "spearman_p": float(stats.spearmanr(*pair.T.values)[1]),
            "pearson": float(stats.pearsonr(*pair.T.values)[0]),
            "pearson_without_spending_outliers": float(stats.pearsonr(*typical.T.values)[0]),
            "promotion_n": int((c["promotion"] == "N").sum()), "promotion_n_pct": float((c["promotion"] == "N").mean() * 100)}


def classify(f: dict, raw: dict) -> tuple[str, str]:
    s, p = f["statement"], " ".join(f["problems"])
    if "인과관계로" in p and "유발한다는 뜻은 아니다" in s:
        return VERIFIER, "인과를 부정하는 문장을 인과 표현으로 판정"
    if "숫자: 18" in p or "숫자: 1,8" in p:
        ok = raw["promotion_n"] == 1872 and round(raw["promotion_n_pct"], 1) == 85.4
        return (VERIFIER if ok else "확인 필요"), "'1872일'의 '72일'을 날짜로 지움. 건수는 맞지만 단위는 일이 아니라 행이 정확함"
    if "600" in p:
        return (TRACE if raw["unique_customers"] == 600 else "확인 필요"), "고유 고객 수 600"
    if "3e-39" in p:
        return (TRACE if 2.5e-39 < raw["spearman_p"] < 3.5e-39 else "확인 필요"), "Spearman p값"
    if "숫자: 17" in p:
        return (TRACE if (raw["visits_min"], raw["visits_max"]) == (0, 17) else "확인 필요"), "방문 횟수 범위. 근거 키 이름도 틀림"
    if "숫자: 0.5" in p:
        return (TRACE if round(raw["income_outlier_pct"], 1) == 0.5 else "확인 필요"), "소득 이상치 비율"
    if "보고하지 않는다" in s:
        return META, "분석하지 않았다는 설명"
    return "확인 필요", ""


def coverage(root: Path) -> list[dict]:
    """데이터 B 에서 소득-지출 상관 방법과 표기 오류를 구체적으로 짚었는지."""
    out = []
    for arch in ("multi", "single"):
        for i in range(1, 6):
            run = RunRecord.model_validate_json((root / "reports" / f"live_dataset_b_{arch}_{i}.json").read_text(encoding="utf-8"))
            text = " ".join(it.statement for it in run.report.items)
            methods = sorted({t.params["method"] for r in run.results for t in r.statistical_results
                              if t.tool == "analyze_correlation" and PAIR <= set(t.params["columns"])})
            cited = sorted({k.split(":")[0] for it in run.report.items for k in it.evidence_keys
                            if k.startswith("corr_") and all(c in k for c in PAIR) and k.split(":")[0] in ("corr_pearson", "corr_spearman")})
            out.append({"architecture": arch, "run": i, "methods": methods, "cited": cited, "names_seoul_variant": "seoul" in text,
                        "limitations_say_n560": any("n=560" in s for s in run.report.limitations)})
    return out


def build(root: Path = FINAL) -> dict:
    raw = raw_checks()
    flagged = json.loads((root / "benchmarks" / "live" / "analysis.json").read_text(encoding="utf-8"))["flagged"]
    items = []
    for f in flagged:
        verdict, note = classify(f, raw)
        items.append({**f, "audit": verdict, "note": note})
    return {"raw": raw, "flagged": items, "coverage": coverage(root)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    result = build()
    print(json.dumps(result["raw"], indent=1))
    print(pd.DataFrame(result["flagged"])[["dataset", "architecture", "run", "audit", "note"]].to_string())
    print(pd.DataFrame(result["coverage"]).to_string())


if __name__ == "__main__":
    main()
