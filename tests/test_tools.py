import json
import math

import numpy as np
import pandas as pd
import pytest

from core.config import Settings
from core.metrics import load_truth
from tools.profiling import DataError, Dataset, build_profile, load_table
from tools.registry import TOOLS, ToolSession, applicable_tools


def session(ds, calls=20):
    return ToolSession(ds, list(TOOLS), list(ds.raw.columns), calls)


def run(ds, tool, **params):
    ok, out = session(ds).execute(tool, params)
    assert ok, out
    return out


def test_kinds(small):
    assert small.kinds == {"x": "numeric", "y": "numeric", "g": "categorical", "t": "numeric", "d": "datetime"}


def test_quality_counts(small):
    f = run(small, "check_quality", columns=["x", "g", "t"]).facts
    assert (f["missing_count:g"], f["type_mismatch_count:t"], f["label_variant_count:g"], f["duplicate_rows"]) == (1, 1, 1, 0)


def test_outlier_bounds(small):
    f = run(small, "detect_outliers", columns=["x"]).facts
    assert f["outlier_count_iqr1.5:x"] == 1 and f["outlier_max_iqr1.5:x"] == 100


def test_correlation_and_trend(small):
    assert run(small, "analyze_correlation", columns=["x", "y"]).facts["corr_pearson:x~y"] == pytest.approx(1, abs=1e-3)
    f = run(small, "analyze_time_series", date_column="d", value_column="x", frequency="month").facts
    assert f["ts_periods:mean:x@month"] == 6 and f["ts_change_pct:mean:x@month"] == 9900


@pytest.mark.parametrize("name", ["a", "b", "c"])
def test_tools_match_independent_truth(sample, name):
    ds, truth = Dataset(sample(name)), load_truth(f"dataset_{name}")
    nums = ds.of_kind("numeric")
    facts = {}
    for tool, cols in [("check_quality", list(ds.raw.columns)), ("describe_numeric", nums), ("detect_outliers", nums),
                       ("analyze_correlation", nums)]:
        facts |= run(ds, tool, columns=cols).facts
    for key, expected in truth["expected_values"].items():
        assert math.isclose(facts[key], expected, rel_tol=1e-4, abs_tol=1e-6), key


def test_no_datetime_means_no_time_series(sample):
    ds = Dataset(sample("a"))
    tools = applicable_tools(ds.kinds, list(ds.raw.columns))
    assert "analyze_time_series" not in tools and "analyze_categorical" not in tools


def test_tool_session_limits(small):
    s = ToolSession(small, ["describe_numeric"], ["x"], max_calls=2)
    assert not s.execute("check_quality", {"columns": ["x"]})[0]          # 허용되지 않은 도구
    assert not s.execute("describe_numeric", {"columns": ["y"]})[0]       # 할당되지 않은 열
    assert s.execute("describe_numeric", {"columns": ["x"]})[0]
    ok, msg = s.execute("describe_numeric", {"columns": ["x"]})
    assert not ok and "한도" in msg
    assert s.used == 2 and [r.status for r in s.records] == ["denied", "error", "ok", "denied"]


@pytest.mark.parametrize("df", [
    pd.DataFrame({"a": [1.0]}), pd.DataFrame({"a": [None, None, None]}), pd.DataFrame({"a": [5, 5, 5, 5], "b": [1, 2, 3, 4]}),
    pd.DataFrame({"a": [np.inf, 1, 2, 3, 4], "c": list("xxyyy")}), pd.DataFrame({"텍스트": ["가나다", "라마바"]}),
    pd.DataFrame({"flag": [True, False, True, False], "v": [1, 2, 3, 4]}),
    pd.DataFrame({"d": pd.date_range("2024-01-01", periods=5), "v": [1, 2, None, 4, 5]})])
def test_edge_data_never_crashes_or_emits_nan(df):
    from core.rules import _default_params
    ds = Dataset(df)
    cols = list(df.columns)
    s = session(ds, 50)
    for t in applicable_tools(ds.kinds, cols):
        for p in _default_params(t, ds.kinds, cols):
            s.execute(t, p)
    json.dumps([r.model_dump() for r in s.results], allow_nan=False)
    json.dumps(build_profile(ds), allow_nan=False)


def test_load_table_limits():
    s = Settings(max_rows=3, max_columns=2)
    assert load_table("이름,값\n가,1".encode("cp949"), "a.csv", s).shape == (1, 2)
    for raw, name in [(b"a\n1\n2\n3\n4", "a.csv"), (b"a,b,c\n1,2,3", "a.csv"), (b"a", "a.txt"), (b"a,b\n", "a.csv")]:
        with pytest.raises(DataError):
            load_table(raw, name, s)


def test_profile_has_no_identifier_values(sample):
    text = json.dumps(build_profile(Dataset(sample("b"))), ensure_ascii=False)
    assert "C0001" not in text


def test_samples_are_reproducible(tmp_path):
    from data.generate_samples import HERE, main
    main(tmp_path)
    for p in tmp_path.rglob("*.*"):
        assert p.read_bytes().replace(b"\r\n", b"\n") == (HERE / p.relative_to(tmp_path)).read_bytes().replace(b"\r\n", b"\n")
