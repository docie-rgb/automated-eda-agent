"""규칙 기반 계획과 문장 생성.

두 곳에서 쓴다. (1) LLM 이 실패했을 때의 대체 경로, (2) API 없이 흐름을 검증하는 MockLLM.
"""
from __future__ import annotations

import uuid

from core.schemas import (AnalysisTask, Finding, PlanOutput, ReportDraft, BodyItem, ReviewOutput, TaskVerdict,
                          WorkerSubmission)
from tools.registry import TASK_TOOLS, applicable_tools

SECTION = {"overview": "overview", "missing": "quality", "duplicate": "quality", "type_mismatch": "quality",
           "label_inconsistency": "quality", "outlier": "outliers", "statistic": "statistics",
           "distribution": "statistics", "relationship": "relationships", "group_difference": "additional",
           "frequency": "additional", "trend": "additional"}
GOAL_WORDS = {"quality": ("품질", "결측", "오류", "정제"), "relationship": ("관계", "상관", "영향", "관련"),
              "categorical": ("집단", "그룹", "비교", "별 "), "time_series": ("추세", "기간", "변화", "시계열", "월별"),
              "descriptive": ("분포", "통계", "이상치")}


MOCK_ORDER = ("check_quality", "describe_numeric", "analyze_correlation", "compare_groups", "analyze_time_series",
              "detect_outliers", "analyze_categorical", "analyze_distribution")


def rule_based_plan(profile: dict, goal: str, max_tasks: int) -> PlanOutput:
    cols = {c["name"]: c for c in profile["columns"]}
    kinds = {n: c["kind"] for n, c in cols.items()}
    pick = lambda *ks: [n for n, k in kinds.items() if k in ks]  # noqa: E731
    nums, cats, dates = pick("numeric"), pick("categorical", "boolean"), pick("datetime")
    dirty = profile["duplicate_rows"] or any(c["missing"] or c.get("unparsed_values") for c in cols.values())

    def task(kind, title, objective, columns):
        tools = [t for t in TASK_TOOLS[kind] if t in applicable_tools(kinds, columns)]
        return AnalysisTask(task_id=f"{kind}_1", task_type=kind, title=title, objective=objective,
                            target_columns=columns, allowed_tools=tools, expected_output="근거 키가 있는 발견사항")

    if not dirty and not cats and not dates and len(nums) <= 4 and profile["rows"] <= 500:
        t = task("general", "통합 분석", "품질, 기술통계, 분포, 상관을 한 번에 점검", list(cols))
        return PlanOutput(rationale="열이 적고 품질 문제가 없어 워커 한 개로 충분합니다.", tasks=[t])
    tasks = [task("quality", "데이터 품질 점검", "결측, 중복, 자료형, 표기 문제를 점검", list(cols))]
    if nums:
        tasks.append(task("descriptive", "수치형 변수의 통계와 분포", "기술통계, 분포, 이상치를 확인", nums))
    if len(nums) >= 2:
        tasks.append(task("relationship", "변수 간 관계", "수치형 변수의 상관을 확인", nums[:12]))
    if cats:
        tasks.append(task("categorical", "범주별 구성과 집단 비교", "빈도와 집단별 차이를 확인", cats + nums))
    if dates and nums:
        tasks.append(task("time_series", "기간별 변화", "기간별 집계와 추세를 확인", dates + nums + cats))
    tasks = [t for t in tasks if t.allowed_tools]
    tasks.sort(key=lambda t: -any(w in goal for w in GOAL_WORDS.get(t.task_type, ())))
    return PlanOutput(rationale="변수 유형과 품질 문제 유무에 따라 규칙으로 과제를 나눴습니다.", tasks=tasks[:max_tasks])


def _default_params(tool: str, kinds: dict[str, str], columns: list[str]) -> list[dict]:
    nums = [c for c in columns if kinds.get(c) == "numeric"]
    cats = [c for c in columns if kinds.get(c) in ("categorical", "boolean")]
    dates = [c for c in columns if kinds.get(c) == "datetime"]
    if tool in ("profile_data", "check_quality"):
        return [{"columns": columns}]
    if tool in ("describe_numeric", "analyze_distribution", "detect_outliers"):
        return [{"columns": nums}]
    if tool == "analyze_correlation":
        return [{"columns": nums[:12]}]
    if tool == "analyze_categorical":
        return [{"columns": cats}]
    if tool == "compare_groups":
        return [{"group_column": c, "value_column": v} for v in nums[::-1] for c in cats[:1]][:2]
    base = {"date_column": dates[0], "value_column": nums[-1]}
    return [base] + ([{**base, "group_column": cats[0]}] if cats else [])


def mock_tool_calls(payload: dict, tool_names: list[str], observed: list[dict]) -> list[dict]:
    submit = next(n for n in tool_names if n.startswith("submit_"))
    call = lambda name, args: {"name": name, "args": args, "id": f"mock_{uuid.uuid4().hex[:12]}"}  # noqa: E731
    if not observed:
        usable = applicable_tools(payload["column_kinds"], payload["columns"])
        planned = [(t, p) for t in MOCK_ORDER if t in usable and t in tool_names
                   for p in _default_params(t, payload["column_kinds"], payload["columns"])]
        return [call(t, p) for t, p in planned[:payload["max_tool_calls"]]]
    facts = {**payload.get("profile_facts", {}), **payload.get("previous_facts", {})}
    for o in observed:
        facts.update(o.get("facts", {}))
    findings = findings_from_facts(facts)
    out = (report_from_findings(findings, facts) if submit == "submit_report"
           else WorkerSubmission(findings=findings, limitations=["규칙으로 만든 문장이라 맥락 해석이 없습니다."]))
    return [call(submit, out.model_dump())]


def mock_structured(payload: dict, schema):
    if schema is PlanOutput:
        return rule_based_plan(payload["profile"], payload["goal"], payload["max_tasks"])
    if schema is ReviewOutput:
        return ReviewOutput(verdicts=[TaskVerdict(task_id=r["task_id"], acceptable=True, issues=[],
                                                  rework_instruction="") for r in payload["results"]])
    if schema is ReportDraft:
        found = [Finding(**f) for r in payload["results"] for f in r["findings"]]
        return report_from_findings(found, payload["facts"])
    if schema is WorkerSubmission:
        return WorkerSubmission(findings=findings_from_facts(payload["facts"]), limitations=[])
    raise ValueError(schema)


def _fmt(v) -> str:
    return f"{v:,}" if isinstance(v, int) else f"{v:,.4g}" if abs(v) < 1000 else f"{v:,.1f}"


def findings_from_facts(facts: dict) -> list[Finding]:
    out: list[Finding] = []

    def add(category, statement, columns, keys, severity="info"):
        out.append(Finding(category=category, statement=statement, columns=columns, evidence_keys=keys, severity=severity))

    if facts.get("duplicate_rows"):
        add("duplicate", f"모든 값이 같은 중복 행이 {_fmt(facts['duplicate_rows'])}행 있습니다.", [], ["duplicate_rows"], "warning")
    for key, v in facts.items():
        stat, _, col = key.partition(":")
        if v is None or not col:
            continue
        if stat == "missing_count" and v:
            add("missing", f"{col} 열에 결측치가 {_fmt(v)}건 있습니다.", [col], [key], "warning")
        elif stat == "type_mismatch_count" and v:
            add("type_mismatch", f"{col} 열에 해당 자료형으로 읽히지 않는 값이 {_fmt(v)}건 있습니다.", [col], [key], "warning")
        elif stat == "label_variant_count" and v:
            add("label_inconsistency", f"{col} 열에 대소문자나 공백만 다른 표기가 {_fmt(v)}건 있습니다.", [col], [key], "warning")
        elif stat.startswith("outlier_count_") and v:
            add("outlier", f"{col} 열에서 기준을 벗어난 값이 {_fmt(v)}건 확인됩니다.", [col], [key], "warning")
        elif stat == "mean" and f"median:{col}" in facts and f"std:{col}" in facts:
            add("statistic", f"{col} 의 평균은 {_fmt(v)}, 중앙값은 {_fmt(facts[f'median:{col}'])}입니다.", [col],
                [key, f"median:{col}"])
        elif stat == "skewness" and abs(v) >= 1:
            add("distribution", f"{col} 분포가 한쪽으로 치우쳐 있습니다(왜도 {_fmt(v)}).", [col], [key])
        elif stat in ("corr_pearson", "corr_spearman"):
            a, b = col.split("~", 1)
            text = (f"{a} 와 {b} 사이에 {'양' if v > 0 else '음'}의 상관이 있습니다(r={_fmt(v)})." if abs(v) >= 0.3
                    else f"{a} 와 {b} 사이에 뚜렷한 상관은 확인되지 않습니다(r={_fmt(v)}).")
            add("relationship", text, [a, b], [key])
        elif stat == "eta_squared":
            value, group = col.split("|", 1)
            text = f"{group} 집단에 따라 {value} 값이 다릅니다" if v >= 0.01 else f"{group} 집단별 {value} 차이는 거의 없습니다"
            add("group_difference", f"{text}(에타제곱 {_fmt(v)}).", [value, group], [key])
        elif stat == "ts_change_pct":
            value = col.split(":", 1)[1].split("@")[0]
            who = f" ({col.split('|', 1)[1]})" if "|" in col else ""
            add("trend", f"{value}{who} 값은 첫 기간보다 마지막 기간에 {_fmt(abs(v))}% {'증가' if v > 0 else '감소'}했습니다.",
                [value], [key])
    return out


def report_from_findings(findings: list[Finding], facts: dict) -> ReportDraft:
    seen, items = set(), []
    base = [k for k in ("row_count", "column_count") if k in facts]
    if len(base) == 2:
        items.append(BodyItem(section="overview", category="overview", columns=[], evidence_keys=base, severity="info",
                                statement=f"데이터는 {_fmt(facts['row_count'])}행, {_fmt(facts['column_count'])}열입니다."))
    for f in findings:
        if (f.category, f.statement) in seen:
            continue
        seen.add((f.category, f.statement))
        items.append(BodyItem(section=SECTION[f.category], **f.model_dump()))
    top = [i for i in items if i.severity != "info" or i.category in ("relationship", "trend")][:5]
    if not top:
        top = items[:1] or [Finding(category="overview", statement="보고할 발견이 없습니다.", columns=[], evidence_keys=[],
                                    severity="info")]
    key = [Finding(**i.model_dump(exclude={"section"})) for i in top]
    return ReportDraft(key_findings=key, items=items, limitations=["규칙으로 만든 보고서이며 맥락에 대한 해석은 포함하지 않습니다.",
                                                 "상관이나 집단 차이는 인과관계를 뜻하지 않습니다."],
                       next_steps=["품질 문제가 있는 값의 원본을 확인한 뒤 다시 분석하세요."])
