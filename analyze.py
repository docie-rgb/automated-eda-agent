"""비교 실험 결과의 통계와 구조 분석. API 를 호출하지 않는다.

사용법: python analyze.py [--label live]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from agents.reviewer import rule_check
from compare import BENCH, REPORTS, ROLES, load_inputs, load_sample
from core.config import cost_usd
from core.metrics import METRICS, _false_issue, citation_error_only, load_truth
from core.schemas import RunRecord
from tools.profiling import Dataset

HIGHER = ["required_rate", "issue_recall", "key_result_recall", "value_accuracy", "number_accuracy"]
LOWER = ["unsupported_rate", "content_error_rate", "citation_error_rate"]


def describe(rows: pd.DataFrame) -> pd.DataFrame:
    """데이터셋, 구조, 지표별 평균/표준편차(ddof=1)/중앙값/최솟값/최댓값. 실패한 실행은 제외하고 횟수를 따로 센다."""
    done = rows[rows["status"] != "failed"]
    out = []
    for (d, a), g in done.groupby(["dataset", "architecture"]):
        for m in [m for m in METRICS if m in g]:
            v = pd.to_numeric(g[m], errors="coerce").dropna()
            if len(v):
                out.append({"dataset": d, "role": ROLES[d], "architecture": a, "metric": m, "name": METRICS[m][0], "n": len(v),
                            "mean": v.mean(), "std": v.std(), "median": v.median(), "min": v.min(), "max": v.max()})
    return pd.DataFrame(out)


def paired(rows: pd.DataFrame) -> list[dict]:
    """같은 회차의 멀티 - 단일 차이와, 멀티가 우세/동률/열세인 회차 수."""
    out = []
    for d, g in rows[rows["status"] != "failed"].groupby("dataset"):
        wide = {a: x.set_index("run") for a, x in g.groupby("architecture")}
        if len(wide) < 2:
            continue
        for m in HIGHER + LOWER + ["seconds", "input_tokens", "output_tokens", "cost_usd", "tool_calls", "llm_calls"]:
            diff = (pd.to_numeric(wide["multi"][m]) - pd.to_numeric(wide["single"][m])).dropna()
            if diff.empty:
                continue
            better = diff if m in HIGHER else -diff
            out.append({"dataset": d, "metric": m, "pairs": len(diff), "mean_diff": diff.mean(),
                        "multi_better": int((better > 1e-9).sum()), "tie": int((better.abs() <= 1e-9).sum()),
                        "single_better": int((better < -1e-9).sum())})
    return out


def structure(run: RunRecord) -> dict:
    """병렬 실행으로 줄인 시간과 오케스트레이션이 더한 시간/비용."""
    serial = wall = 0.0
    for k in {r.attempt for r in run.results}:
        batch = [r for r in run.results if r.attempt == k]
        serial += sum(r.finished_at - r.started_at for r in batch)
        wall += max(r.finished_at for r in batch) - min(r.started_at for r in batch)

    def cost(records):
        return sum(cost_usd(run.model, c.input_tokens, c.output_tokens) or 0 for c in records)

    workers = [c for c in run.llm_calls if c.node.startswith("worker:")]
    other = [c for c in run.llm_calls if not c.node.startswith("worker:")]
    seconds = {n: sum(s.finished_at - s.started_at for s in run.spans if s.node == n) for n in ("plan", "review", "synthesize")}
    return {"workers": len(run.tasks), "worker_serial_s": serial, "worker_wall_s": wall, "parallel_saved_s": serial - wall,
            "orchestration_s": sum(seconds.values()), **{f"{k}_s": v for k, v in seconds.items()},
            "worker_cost": cost(workers), "orchestration_cost": cost(other),
            "orchestration_tokens": sum(c.input_tokens + c.output_tokens for c in other)}


def trigger(rule_issues: list[str], llm_issues: list[str]) -> str:
    text = " ".join(rule_issues)
    if "실행 오류" in text or "성공한 분석 도구" in text or "비어 있습니다" in text:
        return "실행 실패 또는 빈 결과"
    if "일치하지 않는 숫자" in text or "인과관계" in text or "존재하지 않는 열" in text or "불일치:" in text:
        return "숫자 불일치 등 내용 문제"
    if "근거 키" in text or "유효한 근거" in text:
        return "근거 키 오기재"
    return "코디네이터의 해석 지적" if llm_issues else "기타"


def reworks(run: RunRecord, ds: Dataset, i: int) -> list[dict]:
    """재작업 전후로 검증을 통과한 발견 수를 비교한다."""
    out, tasks = [], {t.task_id: t for t in run.tasks}
    by = {(r.task_id, r.attempt): r for r in run.results}
    rev = {(r.task_id, r.attempt): r for r in run.reviews}
    for (tid, k), v in rev.items():
        if v.decision != "rework" or (tid, k + 1) not in by:
            continue
        before, after, v2 = by[tid, k], by[tid, k + 1], rev[tid, k + 1]
        good0, good1 = (len(rule_check(r, tasks[tid], ds)[1]) for r in (before, after))
        out.append({"dataset": run.dataset, "run": i, "task_id": tid, "trigger": trigger(v.rule_issues, v.llm_issues),
                    "issues_before": v.rule_issues + v.llm_issues, "issues_after": v2.rule_issues + v2.llm_issues,
                    "resolved": v2.decision == "accepted", "findings_before": len(before.findings), "valid_before": good0,
                    "findings_after": len(after.findings), "valid_after": good1,
                    "new_facts": len(set(after.facts()) - set(before.facts())), "extra_tool_calls": after.used_tool_calls(),
                    "extra_cost": sum(cost_usd(run.model, c.input_tokens, c.output_tokens) or 0
                                      for c in run.llm_calls if c.node == f"worker:{tid}:{k + 1}")})
    return out


def analyze(label: str) -> dict:
    rows = pd.DataFrame(json.loads((BENCH / label / "results.json").read_text(encoding="utf-8")))
    datasets = {e["name"]: Dataset(load_sample(e), e["name"]) for e in load_inputs()}
    struct, rework, flagged = [], [], []
    for r in rows[rows["status"] != "failed"].to_dict("records"):
        path = REPORTS / f"{label}_{r['dataset']}_{r['architecture']}_{r['run']}.json"
        run, truth = RunRecord.model_validate_json(path.read_text(encoding="utf-8")), load_truth(r["dataset"])
        if r["architecture"] == "multi":
            struct.append({"dataset": r["dataset"], "run": r["run"], **structure(run)})
            rework += reworks(run, datasets[r["dataset"]], r["run"])
        for it in run.report.items:
            false_issue = _false_issue(it, truth["issue_counts"])
            if not it.grounded or false_issue:
                kind = "근거 키 오기재" if citation_error_only(it) and not false_issue else "내용 오류"
                flagged.append({"dataset": r["dataset"], "architecture": r["architecture"], "run": r["run"], "kind": kind,
                                "statement": it.statement, "problems": it.problems or ["실제로 없는 문제"]})
    stats = describe(rows)
    out = BENCH / label
    stats.round(6).to_csv(out / "stats.csv", index=False, encoding="utf-8-sig")
    failures = rows[rows["status"] != "ok"][["dataset", "architecture", "run", "status", "failure"]].to_dict("records")
    s = pd.DataFrame(struct)
    result = {"label": label, "mode": rows["mode"].dropna().iloc[0], "model": rows["model"].dropna().iloc[0], "roles": ROLES,
              "total_runs": len(rows), "total_cost": float(pd.to_numeric(rows["cost_usd"]).fillna(0).sum()),
              "failures": failures, "stats": stats.to_dict("records"), "paired": paired(rows),
              "structure": struct, "structure_mean": s.groupby("dataset").mean(numeric_only=True).drop(columns="run")
              .reset_index().to_dict("records"), "reworks": rework, "flagged": flagged}
    text = pd.Series([result]).to_json(orient="records", force_ascii=False, indent=1)
    (out / "analysis.json").write_text(json.dumps(json.loads(text)[0], ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--label", default="live")
    a = p.parse_args()
    r = analyze(a.label)
    df = pd.DataFrame(r["stats"])
    df["값"] = df.apply(lambda x: f"{x['mean']:.4g}±{0 if pd.isna(x['std']) else x['std']:.2g} [{x['min']:.4g}, {x['median']:.4g}, {x['max']:.4g}]", axis=1)
    print(df.pivot_table(index="metric", columns=["dataset", "architecture"], values="값", aggfunc="first", sort=False).to_string())
    print(f"\n실행 {r['total_runs']}회, 비용 ${r['total_cost']:.4f}, 실패/대체 {len(r['failures'])}건")
    print(pd.DataFrame(r["structure_mean"]).round(4).to_string())
    print(f"재작업 {len(r['reworks'])}건, 지적된 항목 {len(r['flagged'])}건")


if __name__ == "__main__":
    main()
