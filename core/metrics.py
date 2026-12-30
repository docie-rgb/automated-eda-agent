"""정답 대비 평가. 정답 파일은 이 모듈과 compare.py 만 읽고 에이전트에는 전달하지 않는다."""
from __future__ import annotations

import json
import math
from pathlib import Path

from core.schemas import CheckedItem, RunRecord

TRUTH_DIR = Path(__file__).resolve().parent.parent / "data" / "ground_truth"

METRICS = {
    "required_rate": ("필수 분석 수행률", "정답에 정의된 필수 분석 중 도구로 실제 계산한 비율",
                      "목적에 필요한 분석을 빠뜨리지 않았는지 본다"),
    "issue_recall": ("품질 문제 검출률", "심어 둔 품질 문제 중 근거 검증을 통과한 보고서 항목이 지적한 비율",
                     "EDA의 기본 역할인 오류 발견 능력을 본다"),
    "key_result_recall": ("주요 결과 도달률", "심어 둔 주요 관계나 추세 중 보고서가 보고한 비율",
                          "계산만 하고 결론을 빠뜨리는 경우를 구분한다"),
    "unsupported_rate": ("근거 없는 발견 비율", "근거 검증에 실패했거나 실제로 없는 품질 문제를 지적한 항목 / 전체 항목",
                         "그럴듯하지만 틀린 주장의 정도를 본다"),
    "content_error_rate": ("내용 오류 비율", "숫자 불일치, 없는 열, 인과 표현, 근거 없음, 실제로 없는 문제 지적 / 전체 항목",
                           "근거 없는 발견 중 실제로 잘못된 내용만 본다"),
    "citation_error_rate": ("근거 키 오기재 비율", "숫자는 모두 맞지만 존재하지 않는 근거 키를 적은 항목 / 전체 항목",
                            "표기 실수를 분석 오류와 구분한다"),
    "value_accuracy": ("계산 정확도", "도구 결과 중 독립 계산한 기대값과 상대오차 1e-4 이내로 일치한 비율",
                       "두 구조가 같은 도구를 쓰므로 도구 자체를 검증하는 값이다"),
    "number_accuracy": ("보고서 숫자 일치율", "보고서 문장 속 숫자 중 인용한 근거 값과 일치한 비율",
                        "계산값이 문장으로 옮겨지면서 바뀌지 않았는지 본다"),
    "tool_calls": ("도구 호출 수", "실행을 시도한 분석 도구 호출 수(한도 초과로 거부된 호출 제외)", "호출 예산 통제를 확인한다"),
    "llm_calls": ("LLM 호출 수", "계획, 워커, 점검, 종합을 모두 합한 수", "구조가 만드는 추가 호출을 드러낸다"),
    "input_tokens": ("입력 토큰", "API usage 합계", "비용의 구성 요소"),
    "output_tokens": ("출력 토큰", "API usage 합계(사고 토큰 포함)", "비용의 구성 요소"),
    "seconds": ("실행 시간(초)", "시작부터 보고서 완성까지의 실제 경과 시간", "병렬 실행의 효과를 본다"),
    "cost_usd": ("추정 비용(USD)", "토큰 수 x 공개 단가", "품질 차이가 비용만큼의 가치가 있는지 본다"),
}


def load_truth(name: str) -> dict:
    return json.loads((TRUTH_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _ratio(hit: int, total: int) -> float | None:
    return round(hit / total, 4) if total else None


ISSUE_KEYS = {"missing": "missing_count", "type_mismatch": "type_mismatch_count", "label_inconsistency": "label_variant_count",
              "outlier": "outlier_count_"}


def citation_error_only(item: CheckedItem) -> bool:
    """근거 키 이름만 틀린 경우. 유효한 근거가 하나 이상 있고 문장 속 숫자가 모두 계산값과 맞는다."""
    return (not item.grounded and all(p.startswith("존재하지 않는 근거 키") for p in item.problems)
            and item.numbers_matched == item.numbers_total)


def _content_ok(item: CheckedItem) -> bool:
    return item.grounded or citation_error_only(item)


def _reports_issue(item: CheckedItem, category: str, column: str) -> bool:
    """분류명이 맞거나, 해당 문제의 건수를 근거로 인용했으면 지적한 것으로 본다."""
    if not _content_ok(item) or (column and column not in item.columns):
        return False
    if item.category == category:
        return True
    if category == "duplicate":
        return "duplicate_rows" in item.evidence_keys
    return any(k.startswith(ISSUE_KEYS[category]) and k.endswith(f":{column}") for k in item.evidence_keys)


def _reports_result(item: CheckedItem, target: dict) -> bool:
    if not _content_ok(item) or target.get("text", "") not in item.statement:
        return False
    return any(all(part in k for part in option) for option in target["evidence"] for k in item.evidence_keys)


def _false_issue(item: CheckedItem, counts: dict) -> bool:
    """실제 건수가 0인 품질 문제를 문제로 보고했는가."""
    if item.severity == "info" or item.category not in counts:
        return False
    table = counts[item.category]
    if item.category == "duplicate":
        return table[""] == 0
    known = [c for c in item.columns if c in table]
    return bool(known) and all(table[c] == 0 for c in known)


def evaluate(run: RunRecord, truth: dict) -> dict:
    facts, items = run.tool_facts(), run.report.items
    required = truth["required_analyses"]
    missed = [n for n, prefixes in required.items() if not any(k.startswith(p) for k in facts for p in prefixes)]
    issues = truth["known_issues"]
    undetected = [f"{c}:{col}" for c, col in issues if not any(_reports_issue(i, c, col) for i in items)]
    unreached = [t["name"] for t in truth["key_results"] if not any(_reports_result(i, t) for i in items)]
    unsupported = [i for i in items if not i.grounded or _false_issue(i, truth["issue_counts"])]
    citation = [i for i in unsupported if citation_error_only(i) and not _false_issue(i, truth["issue_counts"])]
    compared = {k: v for k, v in truth["expected_values"].items() if k in facts}
    correct = sum(facts[k] is not None and math.isclose(facts[k], v, rel_tol=1e-4, abs_tol=1e-6) for k, v in compared.items())
    u = run.usage
    cost, by_task = run.cost_usd, run.tool_calls_by_task()
    return {
        "dataset": run.dataset, "architecture": run.architecture, "mode": run.mode, "model": run.model,
        "required_rate": _ratio(len(required) - len(missed), len(required)),
        "issue_recall": _ratio(len(issues) - len(undetected), len(issues)),
        "key_result_recall": _ratio(len(truth["key_results"]) - len(unreached), len(truth["key_results"])),
        "unsupported_rate": _ratio(len(unsupported), len(items)),
        "content_error_rate": _ratio(len(unsupported) - len(citation), len(items)),
        "citation_error_rate": _ratio(len(citation), len(items)),
        "value_accuracy": _ratio(correct, len(compared)),
        "number_accuracy": _ratio(sum(i.numbers_matched for i in items), sum(i.numbers_total for i in items)),
        "tool_calls": run.tool_call_count, "llm_calls": u.llm_calls, "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens, "seconds": round(run.finished_at - run.started_at, 2),
        "cost_usd": None if cost is None else round(cost, 5),
        "tool_calls_by_task": "; ".join(f"{t}={'+'.join(map(str, n))}" for t, n in by_task.items()),
        "max_tool_calls_per_task": max(map(sum, by_task.values()), default=0),
        "rework_tool_calls": sum(sum(n[1:]) for n in by_task.values()),
        "citation_gaps": sum(len(i.uncited_numbers) for i in items),
        "dropped_findings": sum(len(r.dropped_findings) for r in run.reviews),
        "workers": len(run.tasks) or 1, "reworks": sum(r.decision == "rework" for r in run.reviews),
        "content_errors": len(unsupported) - len(citation), "citation_errors": len(citation),
        "failed_llm_calls": sum(not c.ok for c in run.llm_calls),
        "failed_workers": sum(bool(r.errors) for r in run.results),
        "report_items": len(items), "report_by": run.report.generated_by,
        "missed": "; ".join([*missed, *undetected, *unreached]),
        "unsupported": " | ".join(f"{i.statement} [{', '.join(i.problems) or '실제로 없는 문제'}]" for i in unsupported),
    }
