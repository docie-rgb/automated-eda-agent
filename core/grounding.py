"""문장 속 숫자를 도구가 계산한 값과 대조한다. LLM 을 쓰지 않는다."""
from __future__ import annotations

import re

from core.schemas import CheckedItem, FinalReport, Finding, ReportDraft, ReportItem

NUMBER = re.compile(r"(?<![A-Za-z_\d.])-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?")
DATE = re.compile(r"(?:19|20)\d{2}\s*[~-]\s*(?:19|20)\d{2}|\d{4}-\d{1,2}(?:-\d{1,2})?|\d{4}\s*년|\d{1,2}\s*월(?!간)|\d{1,2}\s*일(?!간)|\d{4}Q\d")
# "5% 수준에서 유의", "유의수준 0.05" 는 계산값이 아니라 관례적 판단 기준이다
SIGNIFICANCE = re.compile(r"유의\s*수준\s*(?:0\.\d+|\d+\s*%)|(?:0\.05|0\.01|0\.1|[15]\s*%|10\s*%)\s*(?:유의\s*)?(?:수준|기준)")
CAUSAL = re.compile(r"때문에|초래|야기|유발|원인이다|원인으로 작용|인과관계가 (?:있|입증|확인)")
GLOBAL_KEYS = ("row_count", "column_count", "duplicate_rows")


def _matches(token: str, allowed: list[float], less_than: bool = False, more_than: bool = False,
             approx: bool = False) -> bool:
    text = token.replace(",", "").lstrip("-")
    value = float(text)
    decimals = len(text.split(".")[1]) if "." in text and "e" not in text.lower() else 0
    tol = 0.5 * 10 ** -decimals + 1e-9 if "e" not in text.lower() else abs(value) * 0.05
    if approx and value:
        tol = max(tol, 0.01 * value)
    for v in allowed:
        if (less_than and abs(v) < value) or (more_than and abs(v) > value):
            return True
        if any(abs(abs(v) * scale - value) <= tol for scale in (1, 100)):
            return True
    return False


def check_finding(f: Finding, facts: dict, columns: list[str]) -> tuple[list[str], int, int]:
    """(문제 목록, 문장 속 숫자 수, 근거와 일치한 숫자 수)를 반환한다."""
    problems, total, matched, _ = inspect_finding(f, facts, columns)
    return problems, total, matched


def _fact_columns(key: str, columns: list[str]) -> set[str]:
    target = key.partition(":")[2]
    return {c for c in columns if re.search(rf"(?:^|[:~|@+]){re.escape(c)}(?:$|[:~|@=+])", target)}


def inspect_finding(f: Finding, facts: dict, columns: list[str]) -> tuple[list[str], int, int, list[str]]:
    """check_finding 결과에 인용 누락 목록을 더한다.

    인용 누락은 같은 열에 대해 실제로 계산된 값이지만 evidence_keys 에 적지 않은 숫자다.
    지어낸 숫자가 아니므로 문제로 세지 않고 따로 기록한다.
    """
    problems, gaps = [], []
    if unknown := [c for c in f.columns if c not in columns]:
        problems.append(f"존재하지 않는 열: {', '.join(unknown)}")
    if bad := [k for k in f.evidence_keys if k not in facts]:
        problems.append(f"존재하지 않는 근거 키: {', '.join(bad)}")
    keys = [k for k in f.evidence_keys if k in facts]
    if not keys:
        problems.append("유효한 근거가 없습니다")
    if f.category in ("relationship", "group_difference", "trend") and CAUSAL.search(f.statement):
        problems.append("연관성을 인과관계로 표현했습니다")

    allowed: list[float] = []
    for k in [*keys, *[g for g in GLOBAL_KEYS if g in facts]]:
        for source in (facts[k], k if k in keys else None):  # 키 이름의 기준값(1.5 등)도 허용
            if isinstance(source, bool) or source is None:
                continue
            if isinstance(source, (int, float)):
                allowed.append(float(source))
            else:
                allowed += [float(m.replace(",", "")) for m in re.findall(r"\d+(?:\.\d+)?", str(source))]

    text = f.statement
    for c in sorted(columns, key=len, reverse=True):
        text = text.replace(c, " ")
    text = SIGNIFICANCE.sub(" ", DATE.sub(" ", text))
    related = [float(v) for k, v in facts.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
               and (cols := _fact_columns(k, columns)) and cols <= set(f.columns)]
    total = matched = 0
    for m in NUMBER.finditer(text):
        after = text[m.end():m.end() + 6]
        token = m.group()
        small = re.fullmatch(r"-?\d{1,2}", token) and abs(int(token)) <= 10
        if small and not re.match(r"\s*(건|행|%|퍼센트|점|명)", after):
            continue  # "3개 집단" 같은 세는 말
        total += 1
        less = bool(re.search(r"<\s*$", text[:m.start()])) or bool(re.match(r"\s*(미만|보다 작)", after))
        more = bool(re.search(r">\s*$", text[:m.start()])) or bool(re.match(r"\s*(초과|보다 큰|보다 높)", after))
        approx = bool(re.search(r"(약|대략)\s*$", text[:m.start()]))
        if _matches(token, allowed, less, more, approx):
            matched += 1
        elif len(re.sub(r"\D", "", token).strip("0")) >= 2 and _matches(token, related):
            matched += 1
            gaps.append(token)
        else:
            problems.append(f"근거와 일치하지 않는 숫자: {token}")
    return problems, total, matched, gaps


def verify_report(draft: ReportDraft, facts: dict, columns: list[str], generated_by: str) -> FinalReport:
    """문제가 있는 항목을 지우지 않고 표시만 한다. 두 구조에 똑같이 적용한다."""
    items = []
    key_items = [ReportItem(section="key_findings", **f.model_dump()) for f in draft.key_findings]
    for it in [*key_items, *draft.items]:
        problems, total, matched, gaps = inspect_finding(it, facts, columns)
        items.append(CheckedItem(**it.model_dump(), grounded=not problems, problems=problems,
                                 numbers_total=total, numbers_matched=matched, uncited_numbers=gaps))
    return FinalReport(items=items, limitations=draft.limitations, next_steps=draft.next_steps,
                       generated_by=generated_by)
