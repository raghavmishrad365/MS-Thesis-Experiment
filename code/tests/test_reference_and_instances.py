import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.instances import select  # noqa: E402
from thesis.prompts import format_value  # noqa: E402
from thesis.reference import build_records, driver_set  # noqa: E402

CFG = {"reference_attribution": {"driver_threshold": 0.05, "sensitivity_thresholds": [0.025, 0.10], "top_k_rank": 5}}


def test_driver_set_threshold_on_mass():
    a = np.array([0.5, 0.3, 0.1, 0.06, 0.04])
    assert driver_set(a, 0.05).tolist() == [True, True, True, True, False]
    assert driver_set(a, 0.10).tolist() == [True, True, True, False, False]
    assert driver_set(np.zeros(3), 0.05).tolist() == [False, False, False]


def test_build_records_ranking_sets_and_signs():
    features = ["f1", "f2", "f3", "f4", "f5", "f6"]
    df = pd.DataFrame({"row_id": [7]})
    X = pd.DataFrame([[0] * 6], columns=features)
    y = pd.Series([1])
    values = np.array([[-0.5, 0.3, 0.1, 0.06, 0.04, 0.0]])
    rec = build_records(df, X, y, ["No", "Yes"], np.array([1]), np.array([[0.2, 0.8]]), np.array([[1.4]]), values, np.array([0.0]), CFG)[0]
    assert rec["row_id"] == 7 and rec["predicted_label_name"] == "Yes"
    assert rec["top_k"] == ["f1", "f2", "f3", "f4", "f5"]
    assert rec["rank"]["f1"] == 1 and rec["rank"]["f6"] == 6
    assert rec["sign"]["f1"] == -1 and rec["sign"]["f2"] == 1
    assert rec["genuine"]["0.05"] == ["f1", "f2", "f3", "f4"]
    assert rec["genuine"]["0.1"] == ["f1", "f2", "f3"]
    assert abs(rec["share"]["f1"] - 0.5) < 1e-9


def _frame():
    return pd.DataFrame({"row_id": range(200), "true_label": [1 if i < 40 else 0 for i in range(200)]})


def test_proportional_and_balanced_selection():
    f = _frame()
    p = select(f, 50, "true_label", "proportional", 42)
    assert len(p) == 50 and p["true_label"].sum() == 10
    b = select(f, 50, "true_label", "balanced", 42)
    assert len(b) == 50 and b["true_label"].sum() == 25
    assert select(f, 50, "true_label", "proportional", 42)["row_id"].tolist() == p["row_id"].tolist()


def test_format_value():
    assert format_value(3.0) == "3" and format_value(0.02292) == "0.02292" and format_value(1483.6) == "1483.6"
    assert format_value(True) == "True" and format_value("Mar") == "Mar" and format_value(np.int64(4)) == "4"
