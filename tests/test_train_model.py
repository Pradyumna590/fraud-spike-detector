"""
tests/test_train_model.py
----------------------------
Tests the cost-optimal threshold logic and the time-based split's
leakage guarantee - the two pieces the whole "honest evaluation"
narrative depends on.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from model.train_model import (
    time_based_split,
    time_based_train_val_test_split,
    pick_threshold_by_cost,
    evaluate,
)


def test_time_based_split_no_leakage():
    """Every row in train must have an hour_bucket strictly before every row in test."""
    df = pd.DataFrame({
        "hour_bucket": pd.date_range("2026-01-01", periods=1000, freq="h"),
        "is_fraud_spike": np.random.default_rng(0).integers(0, 2, 1000),
    })
    train, test, cutoff = time_based_split(df, test_frac=0.25)

    assert len(train) > 0 and len(test) > 0
    assert train["hour_bucket"].max() < test["hour_bucket"].min(), (
        "Leakage: some train rows occur after some test rows"
    )
    # roughly the requested 75/25 split
    assert 0.70 < len(train) / len(df) < 0.80


def test_time_based_train_val_test_split_no_leakage():
    """Train < Val < Test chronologically with zero temporal overlap."""
    df = pd.DataFrame({
        "hour_bucket": pd.date_range("2026-01-01", periods=1000, freq="h"),
        "is_fraud_spike": np.random.default_rng(0).integers(0, 2, 1000),
    })
    train, val, test, val_cutoff, test_cutoff = time_based_train_val_test_split(
        df, val_frac=0.15, test_frac=0.20
    )

    assert len(train) > 0 and len(val) > 0 and len(test) > 0
    assert train["hour_bucket"].max() < val["hour_bucket"].min()
    assert val["hour_bucket"].max() < test["hour_bucket"].min()
    assert val_cutoff < test_cutoff
    assert len(train) + len(val) + len(test) == len(df)


def test_pick_threshold_by_cost_prefers_low_fn_cost_regime():
    """
    When false negatives are cheap, the cost-optimal threshold should sit
    HIGHER (more conservative about flagging) than when false negatives
    are expensive. This is the core behavior the whole cost-sensitivity
    story depends on - verify it holds directionally, not just by
    reading the chart.
    """
    rng = np.random.default_rng(42)
    y_true = pd.Series(rng.integers(0, 2, 500))
    # scores correlated with the true label but noisy - realistic setup
    proba = np.clip(y_true.values * 0.5 + rng.normal(0.3, 0.25, 500), 0, 1)

    # monkeypatch the module's cost constants indirectly is fragile; instead
    # call the underlying threshold sweep with explicit low/high costs via
    # the same function signature the module exposes
    import model.train_model as tm

    # Cheap-fraud scenario
    tm.COST_PER_FALSE_NEGATIVE = 20
    _, cheap_row = pick_threshold_by_cost(y_true, proba)

    # Expensive-fraud scenario
    tm.COST_PER_FALSE_NEGATIVE = 5000
    _, expensive_row = pick_threshold_by_cost(y_true, proba)

    assert expensive_row["threshold"] <= cheap_row["threshold"], (
        "When fraud is more expensive, the optimal threshold should not "
        "be HIGHER than when fraud is cheap (should flag more readily)"
    )

    # restore default used elsewhere in the module
    tm.COST_PER_FALSE_NEGATIVE = 2500


def test_evaluate_confusion_matrix_matches_manual_count():
    y_true = pd.Series([1, 1, 0, 0, 1, 0])
    proba = np.array([0.9, 0.1, 0.8, 0.2, 0.6, 0.4])
    threshold = 0.5
    # preds: [1,0,1,0,1,0] -> tp: idx0(1,1)=TP, idx1(1,0)=FN, idx2(0,1)=FP,
    # idx3(0,0)=TN, idx4(1,1)=TP, idx5(0,0)=TN
    metrics, preds = evaluate(y_true, proba, threshold)

    assert metrics["confusion_matrix"]["tp"] == 2
    assert metrics["confusion_matrix"]["fp"] == 1
    assert metrics["confusion_matrix"]["fn"] == 1
    assert metrics["confusion_matrix"]["tn"] == 2


def test_evaluate_cost_beats_naive_when_model_has_signal():
    """A model with real signal should produce lower expected cost than doing nothing."""
    rng = np.random.default_rng(1)
    y_true = pd.Series(rng.integers(0, 2, 300))
    proba = np.clip(y_true.values * 0.7 + rng.normal(0, 0.15, 300), 0, 1)

    _, best_row = pick_threshold_by_cost(y_true, proba)
    metrics, _ = evaluate(y_true, proba, best_row["threshold"])

    assert metrics["total_expected_cost_inr"] < metrics["naive_no_model_cost_inr"], (
        "A model with real predictive signal should beat the do-nothing baseline"
    )
