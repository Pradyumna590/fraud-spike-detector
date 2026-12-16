"""
tests/test_feature_engineering.py
------------------------------------
Tests the leakage-safety guarantees that make the evaluation trustworthy:
rolling baselines must only ever use PRIOR windows, never the current one.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from features.feature_engineering import build_features


def _make_toy_transactions():
    """
    A tiny, hand-built transaction set for one merchant: 10 normal hourly
    windows, then one obvious spike window. Small enough to reason about
    by hand, which is the point of a leakage test.
    """
    rows = []
    base_time = pd.Timestamp("2026-01-01 00:00:00")
    rng = np.random.default_rng(0)

    # 10 normal hours: ~5 transactions/hour with natural variance (Poisson-ish
    # jitter), so the baseline has nonzero variance - a hand-fixed count of
    # exactly 5 every hour would make the z-score denominator zero, which
    # is a fixture flaw, not a real-world scenario.
    for h in range(10):
        n_tx = max(1, int(rng.normal(5, 1.5)))
        for _ in range(n_tx):
            rows.append({
                "merchant_id": "M_TEST",
                "category": "grocery",
                "timestamp": base_time + pd.Timedelta(hours=h, minutes=int(rng.integers(0, 60))),
                "amount": float(rng.normal(100, 10)),
                "geo": "CityA",
                "is_fraud_spike": 0,
                "spike_type": "none",
            })

    # Hour 10: an obvious spike - 50 transactions
    for _ in range(50):
        rows.append({
            "merchant_id": "M_TEST",
            "category": "grocery",
            "timestamp": base_time + pd.Timedelta(hours=10, minutes=int(rng.integers(0, 60))),
            "amount": float(rng.normal(100, 10)),
            "geo": "CityA",
            "is_fraud_spike": 1,
            "spike_type": "velocity",
        })

    return pd.DataFrame(rows)


def test_rolling_baseline_excludes_current_window():
    """
    The core leakage guarantee: merchant_baseline_count_mean at the SPIKE
    hour must be computed only from the 10 prior normal hours (~5 each),
    and must NOT be inflated by the 50-transaction spike itself.
    """
    tx = _make_toy_transactions()
    feats = build_features(tx, rolling_window=24)

    spike_hour = pd.Timestamp("2026-01-01 10:00:00")
    spike_row = feats[feats["hour_bucket"] == spike_hour].iloc[0]

    # If the spike leaked into its own baseline, this would be close to 55
    # (10 normal + 50 spike, averaged in). It must stay close to 5.
    assert spike_row["merchant_baseline_count_mean"] < 10, (
        f"Leakage detected: baseline={spike_row['merchant_baseline_count_mean']} "
        f"is too high - the spike window appears to have leaked into its own baseline"
    )


def test_count_zscore_flags_the_spike():
    """The engineered z-score should be large and positive on the actual spike hour."""
    tx = _make_toy_transactions()
    feats = build_features(tx, rolling_window=24)

    spike_hour = pd.Timestamp("2026-01-01 10:00:00")
    spike_row = feats[feats["hour_bucket"] == spike_hour].iloc[0]
    normal_row = feats[feats["hour_bucket"] == pd.Timestamp("2026-01-01 05:00:00")].iloc[0]

    assert spike_row["count_zscore"] > normal_row["count_zscore"]
    assert spike_row["count_zscore"] > 2.0  # should read as a clear statistical outlier


def test_unfamiliar_geo_frac_not_constant():
    """
    Regression test for a real bug caught during development: the
    unfamiliar-geo feature was accidentally always 1.0 because the 'seen
    geo' history was updated after the whole loop instead of incrementally.
    This test would have caught that bug immediately.
    """
    tx = _make_toy_transactions()
    # Add a later window with a genuinely unfamiliar geo
    extra_rows = []
    rng = np.random.default_rng(1)
    for _ in range(10):
        extra_rows.append({
            "merchant_id": "M_TEST",
            "category": "grocery",
            "timestamp": pd.Timestamp("2026-01-01 15:00:00") + pd.Timedelta(minutes=int(rng.integers(0, 60))),
            "amount": float(rng.normal(100, 10)),
            "geo": "UnfamiliarCity",
            "is_fraud_spike": 1,
            "spike_type": "geo",
        })
    tx = pd.concat([tx, pd.DataFrame(extra_rows)], ignore_index=True)

    feats = build_features(tx, rolling_window=24)
    values = feats["unfamiliar_geo_frac"].unique()

    assert len(values) > 1, "unfamiliar_geo_frac is constant - the incremental-history bug may have regressed"
    unfamiliar_hour = feats[feats["hour_bucket"] == pd.Timestamp("2026-01-01 15:00:00")].iloc[0]
    assert unfamiliar_hour["unfamiliar_geo_frac"] > 0.5


def test_no_nan_or_inf_in_feature_columns():
    """Downstream models will silently misbehave on NaN/inf - these must never leak through."""
    tx = _make_toy_transactions()
    feats = build_features(tx, rolling_window=24)
    for col in feats.attrs["feature_cols"]:
        assert not feats[col].isna().any(), f"{col} contains NaN"
        assert np.isfinite(feats[col]).all(), f"{col} contains inf"
