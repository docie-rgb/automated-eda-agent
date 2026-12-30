# Automated EDA Agent

CSV나 Excel 파일을 올리면 데이터에 맞는 분석 과제를 만들고, 여러 워커가 병렬로 계산한 결과를 점검해 보고서로 정리하는 LangGraph 멀티 에이전트입니다.

**데모: https://docie-automated-eda-agent.streamlit.app** (API 키 없이 모의 실행과 저장된 실제 결과를 볼 수 있습니다. 오래 쓰지 않아 잠들어 있으면 화면의 버튼을 눌러 깨우고 잠시 기다려 주세요.)

**English summary.** An exploratory data analysis agent built with LangGraph's orchestrator-worker pattern. A planner creates one to five tasks depending on the data, workers run in parallel through `Send`, a reviewer reassigns only the tasks that fail, and a synthesizer writes the report. All statistics are computed in Python. Code compares the numbers in the report's findings with the computed values they cite and flags mismatches. It does not check the limitations and next-steps sections, and it does not judge whether the interpretation or the chosen method is appropriate. The repository includes a single-agent baseline and a reproducible comparison harness.

In a frozen 30-run benchmark with Claude Haiku 5.5, the single agent was the better choice for these small tables: the multi-agent version cost 1.6 to 2.9 times as much and took 1.5 to 2.6 times as long, with no clear gain in analytical quality. Automated checks flagged 11 findings, and a follow-up review of those 11 confirmed no wrong analysis among them. That review did not cover the full reports: one misreported sample size was found outside the checked sections, and the multi-agent version chose an outlier-sensitive correlation in all five runs on one dataset. Details are in [REPORT.md](REPORT.md) (Korean).

![워커 병렬 실행과 재작업 타임라인](output/screenshots/03_live_timeline.jpg)

## 주요 기능

- 결측, 중복, 자료형 불일치, 기술통계, 분포, 이상치, 상관, 집단 비교, 시계열 분석
- 변수 유형, 규모, 분석 목적에 따라 과제 수와 구성이 달라지는 계획
- 실패한 과제만 최대 1회 다시 실행
- 발견 문장의 숫자를 인용한 계산값과 대조하고, 맞지 않으면 화면에 표시
- 과제 수, 도구 호출, LLM 호출, 실행 시간의 상한을 코드로 강제
- 워커마다 받은 과제와 돌려준 결과, 실제 시작과 종료 시각으로 그린 타임라인

## 아키텍처

```mermaid
flowchart LR
    S([시작]) --> P[Plan<br/>과제 1~5개 생성]
    P -- Send --> W1[Worker 1]
    P -- Send --> W2[Worker 2]
    P -- Send --> WN[Worker N]
    W1 & W2 & WN -- 리듀서로 누적 --> R{Review<br/>규칙 + LLM 점검}
    R -- 문제 과제만 Send, 최대 1회 --> WR[Worker 재작업]
    WR --> R
    R -- 통과 --> Y[Synthesize]
    Y --> E([보고서])
```

계획이 제안한 과제는 그대로 실행하지 않습니다. 코드가 없는 열을 제거하고, 데이터에 맞지 않는 도구(예: 날짜 열이 없을 때의 시계열 분석)를 빼고, 상한을 적용합니다. 워커는 자기 과제, 관련 열, 허용된 도구만 받습니다. 자세한 설계는 [docs/PLAN.md](docs/PLAN.md)에 있습니다.

## 설치와 실행

**Python 3.13을 권장합니다.** Windows의 Python 3.13에서 새 가상환경 설치, 전체 테스트, 앱 실행을 검증했습니다. Python 3.12와 macOS, Linux의 로컬 환경에서는 직접 검증하지 않았습니다. 공개 데모는 Streamlit Community Cloud(Linux, Python 3.13.18)에서 실행됩니다. Python 3.11에서는 numpy를 설치할 수 없습니다.

```bash
python -m venv .venv            # 여러 버전이 있다면 Windows: py -3.13 -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

**API 키 없이** 모의 LLM 실행, 저장된 실제 실행 결과, 30회 비교 결과를 모두 볼 수 있습니다. 왼쪽 메뉴의 "저장된 결과 보기"와 "성능 비교" 탭을 이용하세요.

### API 키

`.env.example`을 `.env`로 복사하고 `ANTHROPIC_API_KEY`를 입력합니다. 앱에서 실제 실행을 쓰려면 `EDA_ENABLE_LIVE=true`도 필요합니다. 모델은 `EDA_MODEL`로 바꿉니다.

```bash
python compare.py --check-models        # 내 키로 쓸 수 있는 모델 확인
```

### 테스트와 비교 실험

```bash
pytest                                  # API 호출 없음
python compare.py --mode mock           # API 호출 없음
python compare.py --estimate            # 예상 비용만 출력
python compare.py --mode live --runs 5 --yes   # 비용 발생, 고정된 코드에서만 실행
python analyze.py                       # 재현 실험의 통계
python verify_results.py                # 제출용 확정 결과 검증, API 호출 없음
```

제출용 결과는 `results/final/`에 있고, 새 실험은 `output/`에 저장되므로 서로 덮어쓰지 않습니다.

## 성능 비교

Claude Haiku 5.5로 데이터 3종을 구조마다 5회씩, 총 30회 실행했습니다. 실패는 없었고 비용은 $0.259였습니다. 프롬프트와 채점 코드는 실험 전에 해시로 고정했습니다. 단일 에이전트의 도구 예산은 같은 회차 멀티의 실제 호출 수와 같습니다.

| 5회 평균 | A 멀티 | A 단일 | B 멀티 | B 단일 | C 멀티 | C 단일 |
|---|---|---|---|---|---|---|
| 필수 분석, 주요 결과 | 100% | 100% | 100% | 100% | 100% | 100% |
| 자동 검증이 지적한 항목 | 0% | 0% | 1.0% | 8.5% | 1.2% | 2.8% |
| 실행 시간(초) | 30.2 | 20.8 | 55.4 | 21.3 | 53.2 | 29.3 |
| 비용(USD) | 0.0080 | 0.0050 | 0.0134 | 0.0046 | 0.0140 | 0.0069 |

A와 C는 개발 중 조정에 사용했고 B는 독립 검증용입니다.

- **이 규모에서는 단일 에이전트가 더 효율적입니다.** 병렬로 9~23초를 줄였지만 계획, 점검, 종합에 23~42초가 들었습니다.
- **멀티의 장점은 근거 표기의 일관성입니다.** 자동 검증이 지적한 11건을 원본과 대조하니 대부분 인용 누락이었고, 이 11건 중 분석 내용이 틀린 것으로 확인된 항목은 없었습니다.
- **보고서 전체에 오류가 없다는 뜻은 아닙니다.** 자동 검증 범위 밖의 한계 문장에서 잘못 적은 표본 수 1건을 찾았고, 분석 방법은 채점하지 않았습니다.
- **분업이 해가 된 경우도 있습니다.** B에서 멀티는 5회 모두 이상치에 약한 상관계수를 골라 관계를 과소평가했습니다. 단일은 5회 모두 더 적절한 방법을 썼습니다.

![비교 대시보드](output/screenshots/06_benchmark_audit.jpg)

전체 분석은 [REPORT.md](REPORT.md), 시험 과정은 [docs/TRIALS.md](docs/TRIALS.md)에 있습니다.

## 개인정보와 사용량 제한

- 업로드 파일은 앱이 실행되는 서버의 메모리에서만 처리하고 저장하지 않습니다. 모의 LLM은 데이터를 외부로 보내지 않습니다.
- 실제 실행은 Claude API에 분석 목적, 열 이름, 결측과 고유값 수, 요약 통계, 최솟값과 최댓값, 범주 이름과 빈도, 기간별 집계를 보냅니다. 표의 행 전체는 보내지 않지만 **이 항목에 실제 값이 들어갈 수 있으므로** 개인정보나 기밀 데이터는 사용하지 마세요.
- 앱은 실행 전에 비용과 데이터 전송을 알리고, 동의해야 실행 버튼을 엽니다.

![비용과 데이터 전송 고지](output/screenshots/08_live_notice.jpg)

| 실제 실행의 제한 | 기본값 | 설정 | 넘을 수 없는 상한 |
|---|---|---|---|
| 실제 실행 허용 | 꺼짐 | `EDA_ENABLE_LIVE` | |
| 세션당 실행 | 3회 | `EDA_SESSION_RUN_LIMIT` | 5회 |
| 서버 전체 하루 실행 | 30회 | `EDA_DAILY_RUN_LIMIT` | 50회 |
| 서버 전체 하루 추정 비용 | $0.50 | `EDA_DAILY_COST_LIMIT_USD` | $2.00 |
| 동시 실행 | 1건 | | 1건 |

입력은 10MB, 50,000행, 100열까지입니다.

### 공개 배포

**API 키를 등록하지 않는 것을 권장합니다.** 키가 없으면 실제 호출은 불가능하고, 검토에 필요한 결과와 모의 실행은 모두 쓸 수 있습니다. 실제 실행을 열려면 Streamlit Secrets에 `ANTHROPIC_API_KEY`와 `EDA_ENABLE_LIVE = "true"`를 등록합니다. 하루 사용량은 서버를 다시 시작하면 초기화되고 마지막 실행의 비용만큼 한도를 넘을 수 있으므로, Anthropic Console의 지출 한도도 함께 설정하세요.

## 한계

- 변수 유형은 값의 80%가 변환되는지로 판정하므로 잘못 분류될 수 있습니다.
- 숫자 검증은 발견 문장의 숫자가 인용한 값과 일치하는지만 확인합니다. 해석이나 분석 방법이 옳은지는 보장하지 않습니다. 한계와 후속 제안 문장은 검증하지 않습니다.
- 검증기에는 알려진 오탐이 있습니다. "1872일" 같은 표현의 일부를 날짜로 지우고, 인과를 부정하는 문장을 인과 표현으로 볼 수 있습니다.
- 워커끼리 중간 결과를 공유하지 않아, 이상치 정보가 상관 방법 선택에 반영되지 않을 수 있습니다.
- 추세는 계절성을 분리하지 않은 선형회귀이며 다중비교 보정은 하지 않습니다.

## 향후 개선

- 이상치 정보를 관계 분석 워커에 전달
- 단일 에이전트에 점검 단계만 추가한 구조와 비교
- 분석 방법의 적절성을 평가 지표에 추가

## 기술 스택

Python 3.13, LangGraph, LangChain Anthropic, Pydantic, pandas, SciPy, Plotly, Streamlit, pytest

## 구조

`tools/` 분석 도구, `agents/` 노드와 프롬프트, `core/` 설정, 스키마, 검증, 평가, `ui/` 차트와 실제 실행 제한, `results/final/` 제출용 확정 결과, `output/` 새 실험의 출력과 시험 기록. 새 분석은 `tools/registry.py`에 등록하면 모든 에이전트가 쓸 수 있습니다.

예제 데이터는 `data/generate_samples.py`가 고정 시드로 만든 합성 데이터입니다.

## 라이선스

[MIT](LICENSE). 외부 패키지의 라이선스와 저작권 표시는 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 있습니다.
