import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.data import stratified_split  # noqa: E402


def _frame(n=1000, pos=0.15):
    return pd.DataFrame({"a": range(n), "y": [1 if i < int(n * pos) else 0 for i in range(n)]})


def test_split_fractions_and_stratification():
    df = _frame()
    s = stratified_split(df, "y", {"train": 0.7, "validation": 0.15, "test": 0.15}, seed=42)
    assert len(s.train) == 700 and len(s.validation) == 150 and len(s.test) == 150
    for part in (s.train, s.validation, s.test):
        assert abs(part["y"].mean() - 0.15) < 0.01


def test_split_is_deterministic_and_disjoint():
    df = _frame()
    fr = {"train": 0.7, "validation": 0.15, "test": 0.15}
    s1 = stratified_split(df, "y", fr, seed=42)
    s2 = stratified_split(df, "y", fr, seed=42)
    assert s1.test["row_id"].tolist() == s2.test["row_id"].tolist()
    ids = set(s1.train.row_id) | set(s1.validation.row_id) | set(s1.test.row_id)
    assert len(ids) == len(df)
    s3 = stratified_split(df, "y", fr, seed=7)
    assert s3.test["row_id"].tolist() != s1.test["row_id"].tolist()
