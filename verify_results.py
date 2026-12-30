"""제출용 확정 결과(results/final)가 바뀌지 않았는지 확인한다. API 를 호출하지 않으며 확정 결과를 수정하지 않는다.

1. MANIFEST.json 의 해시와 파일을 대조한다.
2. 저장된 실행 기록 30개로 통계와 사후 감사를 다시 계산해 저장된 값과 비교한다.

사용법: python verify_results.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import analyze
import audit

FINAL = Path(__file__).parent / "results" / "final"
MANIFEST = "MANIFEST.json"


def hashes(root: Path) -> dict[str, str]:
    """줄바꿈 차이는 무시한다. Git 이 운영체제에 맞게 줄바꿈을 바꿀 수 있다."""
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and p.name != MANIFEST}


def changed_files(root: Path = FINAL) -> list[str]:
    old, new = json.loads((root / MANIFEST).read_text(encoding="utf-8")), hashes(root)
    return sorted(n for n in old.keys() | new.keys() if old.get(n) != new.get(n))


def recomputed_differences(root: Path = FINAL) -> list[str]:
    """임시 폴더의 복사본으로 다시 계산한다. 확정 결과 폴더에는 쓰지 않는다."""
    saved = analyze.BENCH, analyze.REPORTS
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "final"
        shutil.copytree(root, work)
        try:
            analyze.BENCH, analyze.REPORTS = work / "benchmarks", work / "reports"
            analyze.analyze("live")
        finally:
            analyze.BENCH, analyze.REPORTS = saved
        old, new = hashes(root), hashes(work)
        diff = sorted(n for n in old if old[n] != new[n])
    stored = json.loads((root / "benchmarks" / "live" / "audit.json").read_text(encoding="utf-8"))
    return diff + ([] if json.loads(json.dumps(audit.build(root))) == stored else ["audit.json"])


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    changed, diff = changed_files(), recomputed_differences()
    print("파일 해시: " + ("일치" if not changed else "다름 " + ", ".join(changed)))
    print("통계와 감사 재계산: " + ("일치" if not diff else "다름 " + ", ".join(diff)))
    return 1 if changed or diff else 0


if __name__ == "__main__":
    raise SystemExit(main())
