# 개발계획: 요구사항과 구현 대응

| 요구사항 | 구현 위치 | 검증 |
|---|---|---|
| 입력에 따른 동적 작업 분배 | `agents/planner.py`, `core/rules.py` | `test_worker_count_depends_on_data` |
| Send 기반 병렬 실행 | `graph.py: dispatch_workers` | `test_workers_overlap_in_time` |
| 리듀서 누적 | `core/state.py: EDAState.results` | 위와 같음 |
| 워커 오류 격리, 해당 과제만 재할당 | `agents/worker.py`, `agents/reviewer.py` | `test_failed_worker_is_reassigned_alone_and_others_survive` |
| 재작업 최대 1회 | `Settings.max_rework_per_task` | `test_reviewer_rejection_triggers_one_rework` |
| 과제 5개, 도구 4회 상한 | `sanitize_plan`, `ToolSession` | `test_plan_is_restricted_by_code`, `test_tool_limit_holds_for_a_greedy_worker` |
| LLM 호출 수와 시간 상한 | `core/llm.py: Budget` | `test_llm_call_limit_still_produces_a_report`, `test_time_limit_blocks_calls` |
| 통계값은 Python 으로만 계산 | `tools/` | `test_tools_match_independent_truth` |
| 문장 속 숫자 검증 | `core/grounding.py` | `test_number_grounding`, `test_ungrounded_finding_never_reaches_the_report` |
| 공정한 단일 에이전트 비교 | `baseline.py`, `compare.py` | `test_baseline_respects_the_multi_agent_budget` |
| 정답을 에이전트에 숨김 | `core/metrics.py` 만 읽음 | `test_agents_cannot_see_ground_truth` |
| 원본 행을 프롬프트에 넣지 않음 | `tools/profiling.py: build_profile` | `test_profile_has_no_identifier_values` |

## 분업 설계

| 노드 | 받는 것 | 하는 일 | 내보내는 것 |
|---|---|---|---|
| plan | 프로파일, 분석 목적 | 과제 생성, 코드로 열/도구/개수 제한 | `tasks` |
| worker x N | 자기 과제, 관련 열, 허용 도구 | 도구 호출, 근거 키가 달린 발견 작성 | `results` |
| review | 새 결과와 원본 재계산값 | 규칙 검사, 해석 점검 | `accepted`, `rework` |
| synthesize | 통과한 발견과 인용된 값 | 통합, 최종 숫자 대조 | `report` |

## 설계 결정

- 모든 통계값은 `지표:대상` 키를 가진 평면 사전(`facts`)이다. 문장은 키를 인용해야 하고, 코드가 숫자를 대조한다.
- 데이터프레임은 State 가 아닌 실행 컨텍스트에 둔다. State 와 프롬프트에 원본이 섞이지 않는다.
- 도구 호출 상한 4회는 시도마다 적용한다. 재작업한 과제는 합계가 최대 8회다. 재작업은 이전 계산을 이어받아 필요한 호출만 추가한다. 시도별 호출 수는 `tool_calls_by_task`(예: `3+2`)에 기록하고, 재작업을 포함한 합계가 단일 에이전트의 예산이 된다.
- 최종 보고서에서 근거 검증에 실패한 항목은 지우지 않고 표시한다. 두 구조에 똑같이 적용해 평가가 유리해지지 않게 한다.
- LLM 이 실패하거나 한도에 걸리면 규칙 기반 계획과 보고서로 대체하고 기록을 남긴다. 인증 오류는 즉시 중단한다.
- SDK 는 연결 오류를 1회 자동 재시도하며 이 재시도는 호출 수에 잡히지 않는다.

## 알려진 비교상의 비대칭

- 멀티 에이전트는 점검 단계에서 근거 없는 발견을 제거할 기회가 있고, 단일 에이전트는 스스로 확인해야 한다. 이것이 비교 대상인 구조 차이다.
- 멀티의 종합 단계는 워커가 인용한 값만 본다. 단일은 모든 도구 결과를 본다.
- 두 구조 모두 시작할 때 같은 프로파일(결측 수, 중복 행 수 포함)을 받으며 이는 도구 호출로 세지 않는다.
