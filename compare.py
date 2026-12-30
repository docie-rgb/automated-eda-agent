"""단일 에이전트와 멀티 에이전트의 비교 실험.

  python compare.py --check-models          사용 가능한 Claude 모델 확인
  python compare.py --estimate              예상 호출 수와 비용만 출력 (API 호출 없음)
  python compare.py --mode mock             모의 LLM 으로 전체 흐름 검증 (API 호출 없음)
  python compare.py --freeze --runs 5       프롬프트, 도구, 채점 코드를 고정
  python compare.py --mode live --runs 5 --yes   본 실험 (비용 발생, 고정 상태에서만 실행됨)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from baseline import run_single
from core.config import Settings, cost_usd
from core.llm import list_models
from core.metrics import evaluate, load_truth
from core.schemas import RunRecord
from graph import run_multi

ROOT = Path(__file__).parent
BENCH, REPORTS = ROOT / "output" / "benchmarks", ROOT / "output" / "reports"

# 결과 해석에서의 역할. A와 C는 프롬프트와 채점 코드를 고치는 데 썼다.
ROLES = {"dataset_a": "개발 검증용", "dataset_b": "독립 검증용", "dataset_c": "개발 검증용"}

# 실행 1회당 (LLM 호출, 입력 토큰, 출력 토큰). 2026-12-30 Haiku 5.5 시험 실행의 실측값이다.
# 실측 기준은 (A + C + C)/3 으로, 실행한 적 없는 B 를 C 와 비슷하다고 가정했다.
# 최대 관측은 시험 중 가장 컸던 실행(C, 과제 4개 모두 재작업)이 매번 반복된다고 본 값이다.
# 다른 모델은 토큰 수가 같다고 가정하므로 참고용이다.
MEASURED = {"실측 기준": {"multi": (11, 40_406, 11_764), "single": (3, 24_323, 5_946)},
            "최대 관측 반복": {"multi": (20, 80_919, 32_472), "single": (3, 26_974, 7_864)}}


def load_inputs() -> list[dict]:
    return json.loads((ROOT / "data" / "inputs.json").read_text(encoding="utf-8"))


def load_sample(entry: dict) -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / entry["file"])


def estimate(n_datasets: int, runs: int) -> list[dict]:
    rows = []
    for case, arch in MEASURED.items():
        calls, tin, tout = (sum(a[i] for a in arch.values()) * n_datasets * runs for i in range(3))
        rows += [{"가정": case, "모델": m, "LLM 호출": calls, "입력 토큰": tin, "출력 토큰": tout,
                  "비용(USD)": round(sum(cost_usd(m, a[1], a[2]) for a in arch.values()) * n_datasets * runs, 3)} for m in ("claude-haiku-5-5", "claude-sonnet-5-6")]
    return rows


def save_run(run: RunRecord, name: str) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"{name}.json").write_text(run.model_dump_json(), encoding="utf-8")


def save_rows(rows: list[dict], label: str) -> Path:
    out = BENCH / label
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "results.csv", index=False, encoding="utf-8-sig")
    (out / "results.json").write_text(df.to_json(orient="records", force_ascii=False, indent=1), encoding="utf-8")
    return out


FROZEN = ["agents/*.py", "tools/*.py", "core/*.py", "graph.py", "baseline.py", "compare.py", "analyze.py",
          "data/inputs.json", "data/samples/*.csv", "data/ground_truth/*.json"]
PROTOCOL = ROOT / "data" / "protocol.json"


def fingerprint(settings: Settings) -> dict:
    """실험에 영향을 주는 파일의 해시와 설정. 줄바꿈 차이는 무시한다."""
    files = sorted(p for pattern in FROZEN for p in ROOT.glob(pattern))
    return {"files": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                      for p in files}, "settings": asdict(settings)}


def freeze(settings: Settings, runs: int) -> None:
    body = {"frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "runs": runs,
            "roles": ROLES, **fingerprint(settings)}
    PROTOCOL.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"고정했습니다: 파일 {len(body['files'])}개, 모델 {settings.model}")


def protocol_changes(settings: Settings) -> list[str]:
    if not PROTOCOL.exists():
        return ["data/protocol.json 이 없습니다. 먼저 --freeze 를 실행하세요."]
    old, new = json.loads(PROTOCOL.read_text(encoding="utf-8")), fingerprint(settings)
    names = sorted(set(old["files"]) | set(new["files"]))
    changed = [n for n in names if old["files"].get(n) != new["files"].get(n)]
    return changed + ([] if old["settings"] == new["settings"] else ["설정값"])


def attempt(fn, base: dict, truth: dict, label: str) -> tuple[dict, RunRecord | None]:
    """실행 하나를 수행하고 결과 행을 만든다. 실패도 지우지 않고 행으로 남긴다."""
    start = time.time()
    try:
        run = fn()
    except Exception as e:
        reason = f"{type(e).__name__}: {e}"[:300]
        return {**base, "status": "failed", "failure": reason, "seconds": round(time.time() - start, 2)}, None
    degraded = run.report.generated_by == "rules"
    row = {**base, "status": "degraded" if degraded else "ok", "failure": "; ".join(run.errors) if degraded else "",
           **evaluate(run, truth)}
    save_run(run, f"{label}_{base['dataset']}_{base['architecture']}_{base['run']}")
    return row, run


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="단일/멀티 에이전트 비교")
    p.add_argument("--mode", choices=["mock", "live"], default="mock")
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--datasets", nargs="*", help="예: dataset_a dataset_b")
    p.add_argument("--trial", action="store_true", help="본 실험과 섞이지 않게 trial 로 따로 저장")
    p.add_argument("--estimate", action="store_true")
    p.add_argument("--freeze", action="store_true", help="프롬프트, 도구, 채점 코드의 해시를 기록해 고정")
    p.add_argument("--check-models", action="store_true")
    p.add_argument("--max-cost", type=float, default=1.0, help="누적 추정 비용이 이 값(USD)을 넘으면 중단")
    p.add_argument("--yes", action="store_true", help="live 실행의 비용 발생에 동의")
    a = p.parse_args()
    settings = Settings.from_env()
    label = "trial" if a.trial else a.mode
    if a.check_models:
        models = list_models()
        print("\n".join(models))
        print(f"\n설정된 모델 {settings.model}: {'사용 가능' if settings.model in models else '목록에 없음'}")
        return 0
    if a.freeze:
        freeze(settings, a.runs)
        return 0
    inputs = [i for i in load_inputs() if not a.datasets or i["name"] in a.datasets]
    if a.estimate or (a.mode == "live" and not a.yes):
        print(pd.DataFrame(estimate(len(inputs), a.runs)).to_string(index=False))
        if not a.estimate:
            print("\n비용이 발생합니다. 동의하면 --yes 를 붙여 다시 실행하세요.")
        return 0 if a.estimate else 1

    if label == "live" and (changed := protocol_changes(settings)):
        print("고정된 실험 규약과 다릅니다: " + ", ".join(changed))
        return 1
    rows, spent, budgets = [], 0.0, {}
    # 반복을 바깥에 두어 시간대에 따른 API 속도 차이가 한 데이터셋에 몰리지 않게 한다
    for i in range(1, a.runs + 1):
        for entry in inputs:
            name, truth, df = entry["name"], load_truth(entry["name"]), load_sample(entry)
            common = dict(goal=entry["goal"], name=name, mode=a.mode, settings=settings, delay=0.05)
            for arch in ("multi", "single"):
                if spent >= a.max_cost:
                    print(f"누적 추정 비용 ${spent:.4f} 이 한도 ${a.max_cost:.2f} 에 도달해 중단합니다.")
                    return 2
                # 멀티가 실패하면 같은 데이터셋의 직전 예산을, 그것도 없으면 10회를 쓴다
                fn = ((lambda: run_multi(df, **common)) if arch == "multi"
                      else (lambda: run_single(df, tool_budget=budgets.get(name, 10), **common)))
                row, run = attempt(fn, {"run": i, "dataset": name, "architecture": arch}, truth, label)
                if run and arch == "multi":
                    budgets[name] = run.tool_call_count
                if arch == "single":
                    row["tool_budget"] = budgets.get(name, 10)
                spent += row.get("cost_usd") or 0
                rows.append(row)
                save_rows(rows, label)
                print(f"#{i} {name} {arch} {row['status']}: 검출 {row.get('issue_recall')} 도구 {row.get('tool_calls')} "
                      f"LLM {row.get('llm_calls')} {row['seconds']}초 누적 ${spent:.4f} {row['failure'][:120]}", flush=True)
    print(f"저장: {BENCH / label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
