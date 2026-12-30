"""합성 데이터셋과 정답을 만든다. 시드가 고정되어 언제 실행해도 결과가 같다.

정답의 기대값은 분석 도구를 쓰지 않고 csv 모듈과 numpy 로 따로 계산한다.
사용법: python data/generate_samples.py
"""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
SEED = 20261230


def dataset_a(rng):
    n = 120
    study = rng.uniform(1, 10, n).round(1)
    sleep = rng.uniform(5, 9, n).round(1)
    score = np.clip(35 + 5.2 * study + 1.0 * sleep + rng.normal(0, 5, n), 0, 100).round(1)
    return pd.DataFrame({"study_hours": study, "sleep_hours": sleep, "exam_score": score})


def dataset_b(rng):
    n = 600
    segment = rng.choice(["Basic", "Plus", "Premium"], n, p=[0.5, 0.3, 0.2])
    income = np.clip(rng.normal(4200, 900, n), 1500, 7500).round(0)
    lift = np.select([segment == "Basic", segment == "Plus"], [0, 150], 420)
    spending = (0.12 * income + lift + rng.normal(0, 70, n)).round(1)
    df = pd.DataFrame({
        "customer_id": [f"C{i:04d}" for i in range(1, n + 1)],
        "age": rng.integers(20, 70, n).astype(float),
        "region": rng.choice(["Seoul", "Busan", "Daegu", "Incheon"], n, p=[0.4, 0.25, 0.2, 0.15]),
        "segment": segment, "income": income, "monthly_spending": spending,
        "visits": rng.poisson(8, n).astype(str)})
    idx = rng.permutation(n)
    df.loc[idx[:36], "income"] = np.nan                     # 결측
    df.loc[idx[36:54], "age"] = np.nan                      # 결측
    df.loc[idx[54:62], "monthly_spending"] = rng.uniform(4000, 6000, 8).round(1)  # 이상치
    df.loc[idx[62:74], "visits"] = "미상"                    # 자료형 불일치
    seoul = df.index[df["region"] == "Seoul"][:15]
    df.loc[seoul, "region"] = "seoul"                       # 표기 불일치
    return pd.concat([df, df.iloc[idx[100:114]]], ignore_index=True)  # 중복 14행


def dataset_c(rng):
    dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    t = np.arange(len(dates))
    frames = []
    for store, base, slope in [("강남점", 220, 0.12), ("부산점", 180, 0.05), ("대전점", 160, -0.08)]:
        season = 18 * np.sin(2 * np.pi * t / 365.25)
        units = np.round(base + slope * t + season + rng.normal(0, 12, len(t)))
        frames.append(pd.DataFrame({
            "date": dates.strftime("%Y-%m-%d"), "store": store,
            "promotion": rng.choice(["Y", "N"], len(t), p=[0.15, 0.85]), "units_sold": units,
            "avg_temperature": (13 + 13 * np.sin(2 * np.pi * (t - 105) / 365.25) + rng.normal(0, 2.5, len(t))).round(1)}))
    df = pd.concat(frames, ignore_index=True)
    df["units_sold"] += np.where(df["promotion"] == "Y", 30, 0)
    df["revenue"] = (df["units_sold"] * 12.5 + rng.normal(0, 60, len(df))).round(0)
    idx = rng.permutation(len(df))
    df.loc[idx[:44], "avg_temperature"] = np.nan            # 결측
    df.loc[idx[44:50], "revenue"] = rng.uniform(15000, 20000, 6).round(0)  # 이상치
    return df


# ---------- 정답 계산 (분석 도구와 독립) ----------
def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def to_floats(values):
    out = []
    for v in values:
        try:
            out.append(float(v))
        except ValueError:
            out.append(np.nan)
    return np.array(out)


def truth_for(path, numeric, categorical, pairs):
    header, rows = read(path)
    col = {h: [r[i] for r in rows] for i, h in enumerate(header)}
    counts = {"duplicate": {"": len(rows) - len({tuple(r) for r in rows})}, "missing": {}, "type_mismatch": {},
              "label_inconsistency": {}, "outlier": {}}
    expected = {"row_count": len(rows), "duplicate_rows": counts["duplicate"][""]}
    for h, values in col.items():
        counts["missing"][h] = sum(v == "" for v in values)
        expected[f"missing_count:{h}"] = counts["missing"][h]
    for h in numeric:
        x = to_floats(col[h])
        counts["type_mismatch"][h] = int(np.isnan(x).sum()) - counts["missing"][h]
        x = x[~np.isnan(x)]
        q1, q3 = np.percentile(x, [25, 75])
        counts["outlier"][h] = int(((x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))).sum())
        expected |= {f"type_mismatch_count:{h}": counts["type_mismatch"][h], f"mean:{h}": x.mean(),
                     f"median:{h}": np.median(x), f"std:{h}": x.std(ddof=1), f"min:{h}": x.min(), f"max:{h}": x.max(),
                     f"q25:{h}": q1, f"q75:{h}": q3, f"outlier_count_iqr1.5:{h}": counts["outlier"][h]}
    for h in categorical:
        forms = {}
        for v in col[h]:
            forms.setdefault(v.strip().casefold(), {}).setdefault(v, 0)
            forms[v.strip().casefold()][v] += 1
        counts["label_inconsistency"][h] = sum(sum(d.values()) - max(d.values()) for d in forms.values())
        expected[f"label_variant_count:{h}"] = counts["label_inconsistency"][h]
    for a, b in pairs:
        x, y = to_floats(col[a]), to_floats(col[b])
        ok = ~np.isnan(x) & ~np.isnan(y)
        a, b = sorted((a, b))
        expected[f"corr_pearson:{a}~{b}"] = np.corrcoef(x[ok], y[ok])[0, 1]
    return counts, {k: float(v) for k, v in expected.items()}


SPECS = {
    "dataset_a": dict(
        make=dataset_a, numeric=["study_hours", "sleep_hours", "exam_score"], categorical=[],
        pairs=[("study_hours", "exam_score"), ("sleep_hours", "exam_score")], known_issues=[],
        required={"데이터 품질 점검": ["missing_count:", "type_mismatch_count:"], "시험 점수 기술통계": ["mean:exam_score"],
                  "분포 확인": ["skewness:exam_score"], "시험 점수와의 상관": ["corr_pearson:exam_score~study_hours",
                                                              "corr_spearman:exam_score~study_hours"]},
        key_results=[dict(name="공부 시간과 점수의 양의 상관", evidence=[["corr_", ":exam_score~study_hours"]])]),
    "dataset_b": dict(
        make=dataset_b, numeric=["age", "income", "monthly_spending", "visits"], categorical=["region", "segment"],
        pairs=[("income", "monthly_spending"), ("age", "monthly_spending")],
        known_issues=[["missing", "income"], ["missing", "age"], ["duplicate", ""], ["type_mismatch", "visits"],
                      ["label_inconsistency", "region"], ["outlier", "monthly_spending"]],
        required={"데이터 품질 점검": ["type_mismatch_count:"], "지출 기술통계": ["mean:monthly_spending"],
                  "이상치 탐지": ["outlier_count_"], "소득과 지출의 상관": ["corr_pearson:income~monthly_spending",
                                                              "corr_spearman:income~monthly_spending"],
                  "등급별 지출 비교": ["group_mean:monthly_spending|segment"]},
        key_results=[dict(name="등급별 지출 차이", evidence=[["group_mean:monthly_spending|segment"],
                                                          ["group_median:monthly_spending|segment"]])]),
    "dataset_c": dict(
        make=dataset_c, numeric=["units_sold", "avg_temperature", "revenue"], categorical=["store", "promotion"],
        pairs=[("units_sold", "revenue"), ("units_sold", "avg_temperature")],
        known_issues=[["missing", "avg_temperature"], ["outlier", "revenue"]],
        required={"데이터 품질 점검": ["type_mismatch_count:"], "판매량 기술통계": ["mean:units_sold"],
                  "기간별 추세": ["ts_slope_per_period:"], "지점별 추세": [
                      f"ts_slope_per_period:{a}:units_sold@{f}|store" for a in ("mean", "sum")
                      for f in ("day", "week", "month", "quarter")],
                  "프로모션별 비교": ["group_mean:units_sold|promotion"]},
        key_results=[dict(name="프로모션 여부에 따른 판매량 차이", evidence=[["group_mean:units_sold|promotion"],
                                                                   ["group_median:units_sold|promotion"]]),
                     dict(name="대전점 판매량 감소 추세", text="대전점",
                          evidence=[["ts_slope_per_period", "store=대전점"], ["ts_change_pct", "store=대전점"]])]),
}


def main(out: Path = HERE):
    (out / "samples").mkdir(parents=True, exist_ok=True)
    (out / "ground_truth").mkdir(parents=True, exist_ok=True)
    for i, (name, spec) in enumerate(SPECS.items()):
        path = out / "samples" / f"{name}.csv"
        spec["make"](np.random.default_rng(SEED + i)).to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
        counts, expected = truth_for(path, spec["numeric"], spec["categorical"], spec["pairs"])
        for cat, col in spec["known_issues"]:
            assert counts[cat][col] > 0, (name, cat, col)
        truth = {"dataset": name, "seed": SEED + i, "known_issues": spec["known_issues"], "issue_counts": counts,
                 "required_analyses": spec["required"], "key_results": spec["key_results"], "expected_values": expected}
        (out / "ground_truth" / f"{name}.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
