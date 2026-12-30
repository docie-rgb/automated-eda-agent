"""데이터 적재, 변수 유형 판정, 프로파일링."""
from __future__ import annotations

import io
import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas.api import types as pt

from core.config import Settings
from core.schemas import ToolResult

ID_NAME = re.compile(r"(^id$|_id$|^id_|\bid\b|번호$|아이디$)", re.I)
PARSE_RATIO = 0.8  # 값의 80% 이상이 숫자/날짜로 읽히면 그 유형으로 본다


class DataError(ValueError):
    """사용자에게 그대로 보여줄 수 있는 입력 오류."""


def load_table(raw: bytes, filename: str, settings: Settings) -> pd.DataFrame:
    if len(raw) > settings.max_file_mb * 1024 * 1024:
        raise DataError(f"파일이 {settings.max_file_mb}MB 제한을 초과합니다.")
    name = filename.lower()
    try:
        if name.endswith(".csv"):
            df = None
            for enc in ("utf-8-sig", "cp949"):
                try:
                    df = pd.read_csv(io.BytesIO(raw), encoding=enc, nrows=settings.max_rows + 1)
                    break
                except UnicodeDecodeError:
                    continue
            if df is None:
                raise DataError("CSV 인코딩을 읽을 수 없습니다. UTF-8 또는 CP949로 저장해 주세요.")
        elif name.endswith(".xlsx"):
            df = pd.read_excel(io.BytesIO(raw), nrows=settings.max_rows + 1, engine="openpyxl")
        else:
            raise DataError("CSV 또는 XLSX 파일만 지원합니다.")
    except DataError:
        raise
    except Exception as e:
        raise DataError(f"파일을 표로 읽지 못했습니다: {type(e).__name__}") from e
    if len(df) > settings.max_rows:
        raise DataError(f"행 수가 {settings.max_rows:,}행 제한을 초과합니다.")
    if df.shape[1] > settings.max_columns:
        raise DataError(f"열 수가 {settings.max_columns}개 제한을 초과합니다.")
    if df.empty:
        raise DataError("데이터가 비어 있습니다.")
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise DataError("이름이 같은 열이 있습니다. 열 이름을 고유하게 바꿔 주세요.")
    return df


def _as_number(s: pd.Series) -> pd.Series:
    if pt.is_numeric_dtype(s):
        return s.astype(float)
    text = s.astype("object").where(s.notna()).map(lambda v: str(v).strip().replace(",", ""), na_action="ignore")
    return pd.to_numeric(text, errors="coerce").astype(float)


def _as_date(s: pd.Series) -> pd.Series:
    if pt.is_datetime64_any_dtype(s):
        return s.dt.tz_localize(None) if getattr(s.dt, "tz", None) else s
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(s.astype("object"), errors="coerce", format="mixed")


def infer_kind(s: pd.Series) -> str:
    present = s.dropna()
    n = len(present)
    if n == 0:
        return "empty"
    unique_ratio = present.nunique() / n
    looks_id = bool(ID_NAME.search(str(s.name))) and unique_ratio >= 0.9
    if pt.is_bool_dtype(s):
        return "boolean"
    if pt.is_datetime64_any_dtype(s):
        return "datetime"
    if pt.is_numeric_dtype(s):
        return "id" if looks_id else "numeric"
    if looks_id:
        return "id"
    if _as_number(present).notna().mean() >= PARSE_RATIO:
        return "numeric"
    if present.astype(str).str.contains(r"\d", regex=True).mean() >= PARSE_RATIO \
            and _as_date(present).notna().mean() >= PARSE_RATIO:
        return "datetime"
    if present.nunique() <= max(20, 0.05 * n):
        return "categorical"
    return "text"


@dataclass
class Dataset:
    """원본(raw)과 유형 변환본(clean). 워커 스레드들이 읽기 전용으로 공유한다."""
    raw: pd.DataFrame
    name: str = "dataset"
    kinds: dict[str, str] = field(init=False)
    clean: pd.DataFrame = field(init=False)

    def __post_init__(self):
        self.kinds = {c: infer_kind(self.raw[c]) for c in self.raw.columns}
        cols = {}
        for c, kind in self.kinds.items():
            s = self.raw[c]
            if kind == "numeric":
                cols[c] = _as_number(s).replace([np.inf, -np.inf], np.nan)
            elif kind == "datetime":
                cols[c] = _as_date(s)
            elif kind in ("categorical", "boolean"):
                cols[c] = s.map(lambda v: str(v).strip(), na_action="ignore").astype("object")
            else:
                cols[c] = s
        self.clean = pd.DataFrame(cols, index=self.raw.index)

    def of_kind(self, *kinds: str) -> list[str]:
        return [c for c, k in self.kinds.items() if k in kinds]

    def unparsed_count(self, col: str) -> int:
        """값은 있지만 판정된 유형으로 읽히지 않는 칸의 수."""
        if self.kinds[col] not in ("numeric", "datetime"):
            return 0
        return int((self.raw[col].notna() & self.clean[col].isna()).sum())


def num(x) -> float | int | None:
    """JSON 에 안전한 숫자. 유한하지 않으면 None."""
    if x is None:
        return None
    x = float(x)
    if not np.isfinite(x):
        return None
    if x.is_integer() and abs(x) < 1e15:
        return int(x)
    return float(f"{x:.6g}")


def profile_data(ds: Dataset, columns: list[str]) -> ToolResult:
    df = ds.raw
    facts = {"row_count": len(df), "column_count": df.shape[1]}
    for c in columns:
        facts[f"kind:{c}"] = ds.kinds[c]
        facts[f"unique_count:{c}"] = int(df[c].nunique())
        facts[f"missing_count:{c}"] = int(df[c].isna().sum())
    return ToolResult(tool="profile_data", params={"columns": columns},
                      method="행/열 개수, 저장 자료형과 실제 값으로 변수 유형 판정",
                      variables=columns, criteria=f"{PARSE_RATIO:.0%} 이상 변환 가능하면 숫자/날짜로 판정",
                      sample_size=len(df), facts=facts)


def build_profile(ds: Dataset) -> dict:
    """LLM 에 전달하는 요약. 원본 행은 포함하지 않는다.

    범주 이름은 고유값 20개 이하 범주형 열에서 상위 5개만 포함한다.
    """
    df, n = ds.raw, len(ds.raw)
    cols = []
    for c in df.columns:
        info = {"name": c, "kind": ds.kinds[c], "dtype": str(df[c].dtype),
                "missing": int(df[c].isna().sum()), "unique": int(df[c].nunique())}
        if ds.unparsed_count(c):
            info["unparsed_values"] = ds.unparsed_count(c)
        clean = ds.clean[c]
        if ds.kinds[c] == "numeric":
            info["min"], info["max"] = num(clean.min()), num(clean.max())
        elif ds.kinds[c] == "datetime":
            info["min"], info["max"] = str(clean.min().date()), str(clean.max().date())
        elif ds.kinds[c] in ("categorical", "boolean") and info["unique"] <= 20:
            info["top_values"] = [str(v)[:40] for v in clean.value_counts().index[:5]]
        cols.append(info)
    return {"dataset": ds.name, "rows": n, "column_count": df.shape[1],
            "duplicate_rows": int(df.duplicated().sum()), "columns": cols}


def profile_facts(profile: dict) -> dict:
    """프로파일 값을 보고서 근거로 인용할 수 있도록 facts 형식으로 변환."""
    facts = {"row_count": profile["rows"], "column_count": profile["column_count"],
             "duplicate_rows": profile["duplicate_rows"]}
    for c in profile["columns"]:
        facts[f"missing_count:{c['name']}"] = c["missing"]
        facts[f"unique_count:{c['name']}"] = c["unique"]
    return facts
