import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.config import Settings  # noqa: E402
from tools.profiling import Dataset  # noqa: E402


@pytest.fixture
def settings():
    return Settings()


@pytest.fixture
def sample():
    return lambda n: pd.read_csv(ROOT / "data" / "samples" / f"dataset_{n}.csv")


@pytest.fixture
def small():
    return Dataset(pd.DataFrame({
        "x": [1, 2, 3, 4, 5, 100], "y": [2, 4, 6, 8, 10, 200], "g": ["a", "A", "a", "b", "b", None],
        "t": ["1", "2", "3", "4", "5", "없음"],
        "d": ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01", "2024-05-01", "2024-06-01"]}))
