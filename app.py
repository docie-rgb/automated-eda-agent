"""Streamlit 데모. 실행: streamlit run app.py"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from core.config import Settings
from core.llm import FatalLLMError
from core.metrics import METRICS
from core.schemas import RunRecord, WorkerResult
from graph import run_multi
from tools.profiling import DataError, Dataset, build_profile, load_table
from ui.access import COST_NOTICE, DATA_NOTICE, Limits, LiveGuard, live_block_reason
from ui.charts import ARCH, DATASET, QUALITY, RESOURCE, comparison_figure, phase_figure, render, timeline

ROOT = Path(__file__).parent
FINAL = ROOT / "results" / "final"  # 제출용 확정 결과. 이 앱과 compare.py 는 여기에 쓰지 않는다.
KIND_KO = {"numeric": "숫자", "categorical": "범주", "datetime": "날짜", "boolean": "참/거짓", "id": "식별자",
           "text": "텍스트", "empty": "빈 열"}
SECTIONS = [("key_findings", "핵심 발견"), ("overview", "데이터 개요"), ("quality", "데이터 품질"),
            ("statistics", "기술통계와 분포"), ("relationships", "변수 간 관계"), ("outliers", "이상치와 특이사항"),
            ("additional", "추가 분석")]
DECISION = {"accepted": "통과", "rework": "재할당", "accepted_with_issues": "문제 남음(해당 발견 제외)"}
NO_BAR = {"displayModeBar": False}
ICON = {"info": "", "warning": ":material/warning: ", "critical": ":material/error: "}

st.set_page_config(page_title="Automated EDA Agent", page_icon=":material/analytics:", layout="wide")


def load_secrets():
    """배포 환경에서는 Streamlit Secrets 의 키를 서버 환경변수로만 옮긴다."""
    try:
        for key in st.secrets:
            if (key == "ANTHROPIC_API_KEY" or key.startswith("EDA_")) and not os.getenv(key):
                os.environ[key] = str(st.secrets[key])
    except FileNotFoundError:
        pass


@st.cache_resource
def live_guard() -> LiveGuard:
    return LiveGuard()


@st.cache_data
def sample_inputs() -> list[dict]:
    return json.loads((ROOT / "data" / "inputs.json").read_text(encoding="utf-8"))


@st.cache_data
def stored_runs() -> dict[str, str]:
    """저장된 멀티 에이전트 실행. 실제 실행을 모의 실행보다 앞에 둔다."""
    labels = {i["name"]: i["label"] for i in sample_inputs()}
    out, work = {}, ROOT / "output" / "reports"
    for kind, folder, mode in (("본 실험, 실제 모델", FINAL / "reports", "live"), ("재현 실험, 실제 모델", work, "live"),
                               ("시험 실행, 실제 모델", work, "trial"), ("모의 LLM", work, "mock")):
        for path in sorted(folder.glob(f"{mode}_*_multi_*.json")):
            dataset, n = path.stem.removeprefix(f"{mode}_").split("_multi_")
            out[f"[{kind}] {labels.get(dataset, dataset)} #{n}"] = str(path)
    return out


def clock(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S.%f")[:-4]


def banner(run: RunRecord, stored: bool):
    st.caption(f"표시 중인 결과: {run.dataset}" + (f", 분석 목적: {run.goal}" if run.goal else ""))
    if run.mode == "mock":
        st.warning("모의 LLM 결과입니다. 통계값은 실제로 계산했지만 계획과 문장은 규칙으로 만들었습니다. "
                   "언어모델의 분석 품질을 나타내지 않으며, 실행 시간에는 호출마다 넣은 인위적인 지연이 포함됩니다.", icon=":material/science:")
    if stored and run.mode == "live":
        st.success(f"실제 Claude API로 실행해 저장한 결과입니다. 모의 결과가 아닙니다. 모델 {run.model}, 실행 시각 {run.created_at}", icon=":material/verified:")
    elif stored:
        st.info(f"저장된 결과를 보고 있습니다. 실행 시각 {run.created_at}, 모델 {run.model}", icon=":material/history:")
    elif run.mode == "live":
        st.success(f"방금 실제로 실행한 결과입니다. 모델 {run.model}", icon=":material/bolt:")


def show_overview(profile: dict, df: pd.DataFrame | None):
    cols = profile["columns"]
    a, b, c, d = st.columns(4)
    a.metric("행", f"{profile['rows']:,}")
    b.metric("열", profile["column_count"])
    c.metric("결측 칸", f"{sum(x['missing'] for x in cols):,}")
    d.metric("중복 행", f"{profile['duplicate_rows']:,}")
    kinds = pd.Series([KIND_KO[x["kind"]] for x in cols]).value_counts()
    st.caption("변수 유형: " + ", ".join(f"{k} {v}개" for k, v in kinds.items()))
    st.dataframe(pd.DataFrame([{"열": x["name"], "유형": KIND_KO[x["kind"]], "저장 자료형": x["dtype"], "결측": x["missing"],
                                "고유값": x["unique"], "변환 불가 값": x.get("unparsed_values", 0)} for x in cols]),
                 hide_index=True, width="stretch")
    if df is not None:
        st.subheader("데이터 미리보기")
        st.dataframe(df.head(20), hide_index=True, width="stretch")


def show_worker_output(r: WorkerResult, numbered: bool):
    """워커가 돌려준 발견과, 각 발견이 인용한 계산값."""
    st.markdown("##### 돌려준 결과" + (f" ({r.attempt + 1}차)" if numbered else ""))
    facts = r.facts()
    if not r.findings:
        st.caption("돌려준 발견이 없습니다.")
    for f in r.findings:
        st.markdown(f"- {f.statement}")
        st.caption("근거: " + ", ".join(f"`{k}` = {facts.get(k, '이 시도의 계산값에 없음')}" for k in f.evidence_keys))
    for x in r.limitations:
        st.caption(f"워커가 적은 한계: {x}")
    for x in r.errors:
        st.error(x)


def show_execution(run: RunRecord):
    u = run.usage
    cost = run.cost_usd
    for col, (k, v) in zip(st.columns(5), [
            ("과제", len(run.tasks)), ("도구 호출", run.tool_call_count), ("LLM 호출", u.llm_calls),
            ("토큰", f"{u.input_tokens + u.output_tokens:,}"), ("추정 비용", "없음" if cost is None else f"${cost:.4f}")]):
        col.metric(k, v)
    st.plotly_chart(timeline(run), width="stretch", key="timeline", config=NO_BAR)
    st.caption("막대는 기록된 시작과 종료 시각입니다. 워커 막대가 겹친 구간은 동시에 실행된 구간입니다.")
    st.subheader("워커별 과제와 결과")
    st.caption("오케스트레이터가 나눈 과제입니다. 펼치면 워커가 받은 과제, 돌려준 결과, 점검 내용을 볼 수 있습니다.")
    st.write(run.plan_rationale)
    for n, t in enumerate(run.tasks):
        attempts = [r for r in run.results if r.task_id == t.task_id]
        reviews = [v for v in run.reviews if v.task_id == t.task_id]
        last = DECISION[reviews[-1].decision] if reviews else "점검 전"
        rework = ", 재작업 1회" if len(attempts) > 1 else ""
        with st.expander(f"{t.title}: {last}{rework}", expanded=n == 0):
            st.markdown("##### 받은 과제")
            st.markdown(f"**지시** {t.objective}")
            st.markdown(f"**대상 열** {', '.join(t.target_columns)}")
            st.markdown(f"**허용 도구** {', '.join(t.allowed_tools)}")
            for r in attempts:
                show_worker_output(r, len(attempts) > 1)
            st.markdown("##### 실행 기록과 점검")
            st.dataframe(pd.DataFrame([{
                "시도": r.attempt + 1, "상태": "오류" if r.errors else "완료", "도구 호출": r.used_tool_calls(),
                "실행한 도구": ", ".join(r.executed_tools), "LLM 호출": r.token_usage.llm_calls,
                "시작": clock(r.started_at), "종료": clock(r.finished_at)} for r in attempts]),
                hide_index=True, width="stretch")
            for v in reviews:
                issues = [*v.rule_issues, *v.llm_issues]
                st.markdown(f"**점검 {v.attempt + 1}차** {DECISION[v.decision]}")
                for x in issues:
                    st.markdown(f"- {x}")
                for x in v.dropped_findings:
                    st.caption(f"보고서에서 제외한 발견: {x}")
                for x in v.notes:
                    st.caption(x)
    if run.errors:
        with st.expander(f"실행 중 기록된 알림 {len(run.errors)}건"):
            for e in run.errors:
                st.markdown(f"- {e}")


def show_results(run: RunRecord):
    facts = _facts(run)
    for key, title in SECTIONS:
        items = [i for i in run.report.items if i.section == key]
        if not items:
            continue
        st.subheader(title)
        for it in items:
            st.markdown(f"- {ICON[it.severity]}{it.statement}")
            if it.uncited_numbers:
                st.caption(f"근거 키를 적지 않은 숫자(계산값과는 일치): {', '.join(it.uncited_numbers)}")
            if not it.grounded:
                st.caption(f":material/flag: 근거 확인 실패: {'; '.join(it.problems)}")
    with st.expander("보고서 문장의 근거 값"):
        rows = [{"문장": i.statement, "근거 키": k, "계산된 값": str(facts.get(k, "없음"))}
                for i in run.report.items for k in i.evidence_keys]
        st.dataframe(pd.DataFrame(rows).drop_duplicates(), hide_index=True, width="stretch")
    left, right = st.columns(2)
    with left:
        st.subheader("분석의 한계")
        for x in run.report.limitations:
            st.markdown(f"- {x}")
    with right:
        st.subheader("후속 분석 제안")
        for x in run.report.next_steps:
            st.markdown(f"- {x}")


def _facts(run: RunRecord) -> dict:
    from tools.profiling import profile_facts
    return {**profile_facts(run.profile), **run.tool_facts()}


def show_charts(results: list[WorkerResult]):
    charts = {c.chart_id: c for r in results for c in r.chart_data}
    groups = [("데이터 품질", ("missing",)), ("분포", ("hist:",)), ("박스플롯과 이상치", ("box:",)),
              ("변수 간 관계", ("corr:", "scatter:")), ("범주와 집단 비교", ("freq:", "group:")), ("기간별 변화", ("ts:",))]
    for title, prefixes in groups:
        found = [c for k, c in charts.items() if k.startswith(prefixes)]
        if not found:
            continue
        st.subheader(title)
        cols = st.columns(2)
        for i, c in enumerate(found):
            cols[i % 2].plotly_chart(render(c), width="stretch", key=f"chart_{c.chart_id}", config=NO_BAR)
    with st.expander("계산 결과 표와 분석 방법"):
        for r in [x for w in results for x in w.statistical_results]:
            st.markdown(f"**{r.tool}** {r.method}. 기준: {r.criteria}. 최소 표본 {r.sample_size:,}행")
            st.dataframe(pd.DataFrame([{"지표": k, "값": str(v)} for k, v in r.facts.items()]), hide_index=True, height=200,
                         width="stretch")


def mean_sd(x) -> str:
    rate = x["metric"].endswith(("rate", "recall", "accuracy"))
    sd = 0 if pd.isna(x["std"]) else x["std"]
    if rate:
        return f"{x['mean']:.1%} ± {sd * 100:.1f}%p"
    return f"{x['mean']:,.4f} ± {sd:,.4f}" if x["metric"] == "cost_usd" else f"{x['mean']:,.1f} ± {sd:,.1f}"


def show_audit(audit: dict):
    """고정된 채점이 놓치거나 잘못 센 것을 원본 데이터와 대조한 사후 감사."""
    raw, flagged, cov = audit["raw"], audit["flagged"], audit["coverage"]
    st.subheader("사후 감사: 자동 채점이 보지 못한 것")
    wrong = sum(f["audit"] == "확인 필요" for f in flagged)
    st.markdown(f"- **근거 표기**: 자동 검증이 내용 오류로 분류한 {len(flagged)}건을 원본과 대조했습니다. 이 {len(flagged)}건 중 분석 내용이 틀린 것으로 "
                f"확인된 항목은 {wrong}건이고, 대부분 근거 인용을 빠뜨린 문장이었습니다.\n"
                f"- **분석 방법**: 데이터 B의 소득과 지출 상관을 멀티는 5회 모두 Pearson({raw['pearson']:.2f}), 단일은 5회 모두 "
                f"Spearman({raw['spearman']:.2f})으로 구했습니다. 지출 이상치를 빼면 Pearson도 {raw['pearson_without_spending_outliers']:.2f}입니다. "
                "멀티의 '약한 상관'은 계산은 맞지만 이상치에 끌린 결론입니다.\n"
                f"- **통계값**: 자동 검증 대상이 아닌 한계 문장에서 표본 수를 잘못 적은 보고서가 {sum(c['limitations_say_n560'] for c in cov)}건 있었습니다(단일, B 3회차).")
    st.warning(f"감사한 범위는 자동 검증이 지적한 {len(flagged)}건과 위 두 가지입니다. 보고서 전체에 오류가 없다는 뜻이 아닙니다.", icon=":material/info:")
    st.caption("결과를 본 뒤에 만든 탐색적 분석이며 고정된 지표에는 반영하지 않았습니다.")
    with st.expander("감사 상세"):
        st.dataframe(pd.DataFrame([{"데이터": DATASET[f["dataset"]], "구조": ARCH[f["architecture"]][0], "회차": f["run"],
                                    "감사 결과": f["audit"], "설명": f["note"], "문장": f["statement"]} for f in flagged]),
                     hide_index=True, width="stretch")
        st.dataframe(pd.DataFrame([{"구조": ARCH[c["architecture"]][0], "회차": c["run"], "상관 방법": ", ".join(c["methods"]),
                                    "'seoul' 표기를 구체적으로 지적": "예" if c["names_seoul_variant"] else "아니요"} for c in cov]),
                     hide_index=True, width="stretch")


def show_benchmark():
    work = ROOT / "output" / "benchmarks"
    paths = {"본 실험 (제출용 확정본)": FINAL / "benchmarks" / "live", "재현 실험": work / "live", "모의 LLM 흐름 검증": work / "mock"}
    options = {k: p / "analysis.json" for k, p in paths.items() if (p / "analysis.json").exists()}
    if not options:
        st.info("저장된 비교 결과가 없습니다. `python compare.py --mode mock` 과 `python analyze.py --label mock` 을 실행하면 생성됩니다.")
        return
    choice = st.segmented_control("결과 종류", list(options), default=list(options)[0], key="bench") or list(options)[0]
    data = json.loads(options[choice].read_text(encoding="utf-8"))
    rows = pd.DataFrame(json.loads(options[choice].with_name("results.json").read_text(encoding="utf-8")))
    stats = pd.DataFrame(data["stats"])
    if data["mode"] == "mock":
        st.warning("모의 LLM 결과입니다. 두 구조의 우열을 판단하는 근거가 아닙니다.", icon=":material/science:")
    a, b, c, d = st.columns(4)
    a.metric("전체 실행", f"{data['total_runs']}회")
    b.metric("실패 또는 대체 보고서", f"{len(data['failures'])}회")
    c.metric("재작업", f"{len(data['reworks'])}건")
    d.metric("총 비용", f"${data['total_cost']:.3f}")
    st.caption(f"사전에 수행해 저장한 결과입니다. 모델 {data['model']}. 단일 에이전트의 도구 예산은 짝이 된 멀티 에이전트의 실제 호출 수(재작업 포함)와 "
               "같습니다. A와 C는 개발 중 조정에 사용했고 B는 본 실험에서 처음 사용한 독립 검증용입니다.")

    st.subheader("분석 품질")
    st.plotly_chart(comparison_figure(rows, QUALITY, "실행별 품질 지표"), width="stretch", key="quality", config=NO_BAR)
    st.caption("점은 실행 한 번, 검은 선과 숫자는 평균입니다. 내용 오류와 근거 키 오기재는 낮을수록 좋습니다. A에는 심어 둔 품질 문제가 없습니다.")
    if (audit_path := options[choice].with_name("audit.json")).exists():
        show_audit(json.loads(audit_path.read_text(encoding="utf-8")))
    st.subheader("시간과 비용")
    st.plotly_chart(comparison_figure(rows, RESOURCE, "실행별 자원 사용량"), width="stretch", key="resource", config=NO_BAR)
    st.plotly_chart(phase_figure(data["structure_mean"], rows), width="stretch", key="phase", config=NO_BAR)
    st.dataframe(pd.DataFrame([{
        "데이터": DATASET[s["dataset"]], "평균 워커 수": round(s["workers"], 1), "워커를 차례로 실행했다면(초)": round(s["worker_serial_s"], 1),
        "실제 워커 구간(초)": round(s["worker_wall_s"], 1), "병렬로 줄인 시간(초)": round(s["parallel_saved_s"], 1),
        "계획·점검·종합 시간(초)": round(s["orchestration_s"], 1), "계획·점검·종합 비용(USD)": round(s["orchestration_cost"], 5),
        "워커 비용(USD)": round(s["worker_cost"], 5)} for s in data["structure_mean"]]), hide_index=True, width="stretch")

    st.subheader("평균과 표준편차")
    table = stats.assign(값=stats.apply(mean_sd, axis=1), 구조=stats["architecture"].map({k: v[0] for k, v in ARCH.items()}),
                         데이터=stats["dataset"].map(DATASET))
    st.dataframe(table.rename(columns={"name": "지표"}).pivot_table(index="지표", columns=["데이터", "구조"], values="값", aggfunc="first",
                                                                  sort=False), width="stretch")
    with st.expander("중앙값, 최솟값, 최댓값을 포함한 전체 통계"):
        st.dataframe(table[["데이터", "구조", "name", "n", "mean", "std", "median", "min", "max"]].rename(columns={
            "name": "지표", "n": "실행 수", "mean": "평균", "std": "표준편차", "median": "중앙값", "min": "최솟값", "max": "최댓값"}),
            hide_index=True, width="stretch")
    with st.expander("실행별 원자료"):
        st.dataframe(rows, hide_index=True, width="stretch")
    with st.expander(f"자동 검증이 지적한 항목 {len(data['flagged'])}건"):
        if data["flagged"]:
            st.dataframe(pd.DataFrame([{"데이터": DATASET[f["dataset"]], "구조": ARCH[f["architecture"]][0], "회차": f["run"],
                                        "분류": f["kind"], "문장": f["statement"], "이유": "; ".join(f["problems"])}
                                       for f in data["flagged"]]), hide_index=True, width="stretch")
    with st.expander(f"재작업 {len(data['reworks'])}건의 전후 비교"):
        if data["reworks"]:
            st.dataframe(pd.DataFrame([{"데이터": DATASET[w["dataset"]], "회차": w["run"], "과제": w["task_id"], "원인": w["trigger"],
                                        "해결": "예" if w["resolved"] else "아니요", "유효 발견 전": w["valid_before"],
                                        "유효 발견 후": w["valid_after"], "추가 도구 호출": w["extra_tool_calls"]}
                                       for w in data["reworks"]]), hide_index=True, width="stretch")
    if data["failures"]:
        with st.expander("실패한 실행"):
            st.dataframe(pd.DataFrame(data["failures"]), hide_index=True, width="stretch")
    with st.expander("지표 정의와 선정 이유"):
        st.dataframe(pd.DataFrame([{"지표": n, "계산": c, "선정 이유": w} for n, c, w in METRICS.values()]), hide_index=True,
                     width="stretch")


def execute(df: pd.DataFrame, goal: str, name: str, mode: str, settings: Settings):
    if mode == "mock":
        return analyze_with_progress(df, goal, name, mode, settings)
    limits, used = Limits.load(settings), st.session_state.get("live_runs", 0)
    if reason := live_block_reason(settings):
        return st.error(reason)
    if used >= limits.session_runs:
        return st.error(f"이 세션에서 실행할 수 있는 {limits.session_runs}회를 모두 사용했습니다.")
    try:
        with live_guard().run(limits) as guard:
            st.session_state["live_runs"] = used + 1
            if run := analyze_with_progress(df, goal, name, mode, settings):
                guard.settle(run.cost_usd)
    except PermissionError as e:
        st.error(str(e))


def analyze_with_progress(df: pd.DataFrame, goal: str, name: str, mode: str, settings: Settings) -> RunRecord | None:
    with st.status("분석 계획을 세우고 있습니다", expanded=True) as status:
        titles = {}

        def on_event(kind, data):
            if kind == "custom":
                again = " (재작업)" if data["attempt"] else ""
                st.write(f":material/play_arrow: {titles.get(data['task_id'], data['task_id'])} 시작{again}")
            elif "plan" in data:
                titles.update({t.task_id: t.title for t in data["plan"]["tasks"]})
                st.write(f":material/check: 과제 {len(titles)}개를 만들었습니다")
                status.update(label="워커가 분석하고 있습니다")
            elif "worker" in data:
                for r in data["worker"]["results"]:
                    done = "오류" if r.errors else "완료"
                    st.write(f":material/check: {titles.get(r.task_id, r.task_id)} {done}, 도구 {r.used_tool_calls()}회")
            elif "review" in data:
                n = len(data["review"]["rework"])
                st.write(f":material/check: 점검 완료, 재할당 {n}건")
                status.update(label="재작업을 진행하고 있습니다" if n else "보고서를 종합하고 있습니다")

        try:
            run = run_multi(df, goal=goal, name=name, mode=mode, settings=settings, delay=0.3 if mode == "mock" else 0,
                            on_event=on_event)
        except FatalLLMError as e:
            status.update(label="분석을 중단했습니다", state="error")
            st.error(str(e))
            return None
        status.update(label="분석을 마쳤습니다", state="complete", expanded=False)
    st.session_state["run"], st.session_state["run_df"], st.session_state["stored"] = run, df, False
    return run


def live_controls(settings: Settings, source_id: str) -> bool:
    """실제 실행 전의 고지와 동의. 실행하거나 데이터를 바꾸면 다시 동의해야 한다."""
    limits, used = Limits.load(settings), st.session_state.get("live_runs", 0)
    st.warning(COST_NOTICE, icon=":material/payments:")
    st.warning(DATA_NOTICE, icon=":material/cloud_upload:")
    st.caption(f"이 세션에서 {used}/{limits.session_runs}회 사용. 서버 전체는 하루 {limits.daily_runs}회, 추정 비용 {limits.daily_cost:.2f}달러까지입니다.")
    if reason := live_guard().refusal(limits):
        st.error(reason)
    return st.checkbox("비용 발생과 데이터 전송을 이해했고 동의합니다", key=f"consent_{source_id}_{used}")


def main():
    load_secrets()
    settings, inputs = Settings.from_env(), sample_inputs()
    st.title("Automated EDA Agent")
    st.caption("데이터에 맞게 분석 과제를 나누고, 워커가 병렬로 계산한 결과를 점검해 보고서로 정리합니다.")

    with st.sidebar:
        st.header("데이터 입력")
        source = st.radio("데이터", ["예제 데이터", "파일 업로드", "저장된 결과 보기"], key="source")
        df, goal, name, source_id = None, "", "upload", "none"
        if source == "저장된 결과 보기":
            runs = stored_runs()
            if not runs:
                st.info("저장된 결과가 없습니다.")
            else:
                pick = st.selectbox("결과", list(runs), key="stored_pick")
                if st.button("불러오기", type="primary", width="stretch"):
                    run = RunRecord.model_validate_json(Path(runs[pick]).read_text(encoding="utf-8"))
                    st.session_state.update(run=run, run_df=None, stored=True)
        else:
            if source == "예제 데이터":
                entry = st.selectbox("예제", inputs, format_func=lambda i: i["label"], key="sample")
                df, goal, name = pd.read_csv(ROOT / "data" / entry["file"]), entry["goal"], entry["name"]
                source_id = name
            else:
                up = st.file_uploader(f"CSV 또는 XLSX (최대 {settings.max_file_mb}MB, {settings.max_rows:,}행)",
                                      type=["csv", "xlsx"])
                if up is not None:
                    try:
                        df, name = load_table(up.getvalue(), up.name, settings), "upload"
                        source_id = up.file_id
                    except DataError as e:
                        st.error(str(e))
                st.caption("파일은 이 앱이 실행되는 서버의 메모리에서만 처리하고 저장하지 않습니다. 모의 LLM은 데이터를 외부로 보내지 않습니다.")
            goal = st.text_area("분석 목적 (선택)", value=goal, max_chars=500, key=f"goal_{name}",
                                placeholder="비워 두면 일반적인 탐색을 수행합니다")
            blocked = live_block_reason(settings)
            mode = st.radio("실행 방식", ["모의 LLM (무료)", "Claude 실제 실행 (유료)"], disabled=bool(blocked), key="mode")
            live = not blocked and mode.startswith("Claude")
            if blocked:
                st.caption(blocked + " 실제 모델의 결과는 '저장된 결과 보기'와 '성능 비교' 탭에 있습니다.")
            agreed = live_controls(settings, source_id) if live else True
            if st.button("분석 실행", type="primary", disabled=df is None or not agreed, width="stretch"):
                st.session_state["pending"] = "live" if live else "mock"

    if (mode := st.session_state.pop("pending", None)) and df is not None:
        execute(df, goal, name, mode, settings)

    run: RunRecord | None = st.session_state.get("run")
    tabs = st.tabs(["데이터 개요", "실행 현황", "분석 결과", "성능 비교"])
    if run:
        with tabs[0]:
            banner(run, st.session_state["stored"])
            show_overview(run.profile, st.session_state["run_df"])
        with tabs[1]:
            banner(run, st.session_state["stored"])
            show_execution(run)
        with tabs[2]:
            banner(run, st.session_state["stored"])
            show_results(run)
            show_charts(run.latest_results())
    else:
        with tabs[0]:
            if df is not None:
                show_overview(build_profile(Dataset(df, name)), df)
            else:
                st.info("왼쪽에서 데이터를 선택하거나 업로드하세요.")
        for t in tabs[1:3]:
            t.info("분석을 실행하거나 저장된 결과를 불러오면 여기에 표시됩니다.")
    with tabs[3]:
        show_benchmark()


main()
