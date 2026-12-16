"""
feature_engineering.py
-----------------------
Turns raw transactions into an HOURLY, per-merchant feature table suitable
for a supervised fraud-spike classifier.

Why hourly windows instead of per-transaction rows?
    A single transaction rarely looks fraudulent on its own - it's the
    PATTERN across a short window (a burst of count, a jump in amount,
    an unfamiliar geo mix) that signals a spike. Aggregating to
    merchant-hour windows also matches how this would run in production:
    a streaming job scoring each merchant's latest window against its
    own rolling baseline.

Leakage control:
    Merchant baselines (rolling mean/std of count & amount) are computed
    using ONLY prior windows (shift(1) + expanding/rolling), never the
    current window's own values. This prevents the "spike" from leaking
    into its own baseline and inflating apparent detectability.
"""

import numpy as np
import pandas as pd


def _build_hourly_windows(tx: pd.DataFrame) -> pd.DataFrame:
    tx = tx.copy()
    tx["hour_bucket"] = tx["timestamp"].dt.floor("h")

    grp = tx.groupby(["merchant_id", "hour_bucket"])

    hourly = grp.agg(
        tx_count=("amount", "size"),
        amount_sum=("amount", "sum"),
        amount_mean=("amount", "mean"),
        amount_std=("amount", "std"),
        amount_max=("amount", "max"),
        n_unique_geo=("geo", "nunique"),
        is_fraud_spike=("is_fraud_spike", "max"),  # window is positive if ANY tx in it is
    ).reset_index()

    hourly["amount_std"] = hourly["amount_std"].fillna(0.0)

    # Fraction of transactions in this window from a geo outside the
    # merchant's top-3 historical geographies (computed via a leakage-safe
    # expanding set built up to but not including the current window).
    geo_frac = []
    for merchant_id, sub in tx.groupby("merchant_id"):
        sub = sub.sort_values("timestamp")
        seen_geo_counts: dict[str, int] = {}

        # Group by bucket in chronological order so we can update the
        # "seen geo" history incrementally, bucket by bucket, using only
        # geos observed in STRICTLY EARLIER buckets.
        for hb, bucket_rows in sub.groupby("hour_bucket", sort=True):
            geos = bucket_rows["geo"].tolist()
            total = len(geos)
            known = {g for g, cnt in seen_geo_counts.items() if cnt >= 3}
            unfamiliar = sum(1 for g in geos if g not in known)
            geo_frac.append((merchant_id, hb, unfamiliar / total if total else 0.0))

            # Now fold this bucket's geos into history for FUTURE buckets
            for g in geos:
                seen_geo_counts[g] = seen_geo_counts.get(g, 0) + 1

    geo_frac_df = pd.DataFrame(geo_frac, columns=["merchant_id", "hour_bucket", "unfamiliar_geo_frac"])
    hourly = hourly.merge(geo_frac_df, on=["merchant_id", "hour_bucket"], how="left")
    hourly["unfamiliar_geo_frac"] = hourly["unfamiliar_geo_frac"].fillna(0.0)

    return hourly.sort_values(["merchant_id", "hour_bucket"]).reset_index(drop=True)


def build_features(tx: pd.DataFrame, rolling_window: int = 24 * 7) -> pd.DataFrame:
    """
    Build the final leakage-safe feature table.

    Parameters
    ----------
    tx : raw transaction dataframe (from generate_data.py)
    rolling_window : number of PRIOR hourly buckets used to establish each
        merchant's rolling baseline (default: 7 days of hourly buckets)

    Returns
    -------
    pd.DataFrame with one row per (merchant, hour) and engineered features,
    ready to feed into the model.
    """
    hourly = _build_hourly_windows(tx)

    feature_frames = []
    for merchant_id, g in hourly.groupby("merchant_id"):
        g = g.sort_values("hour_bucket").reset_index(drop=True)

        # Rolling baseline computed on PRIOR windows only (shift(1))
        roll_count_mean = g["tx_count"].shift(1).rolling(rolling_window, min_periods=5).mean()
        roll_count_std = g["tx_count"].shift(1).rolling(rolling_window, min_periods=5).std()
        roll_amount_mean = g["amount_mean"].shift(1).rolling(rolling_window, min_periods=5).mean()
        roll_amount_std = g["amount_mean"].shift(1).rolling(rolling_window, min_periods=5).std()

        g["merchant_baseline_count_mean"] = roll_count_mean
        g["merchant_baseline_amount_mean"] = roll_amount_mean

        # Z-scores relative to the merchant's own rolling baseline
        g["count_zscore"] = (g["tx_count"] - roll_count_mean) / roll_count_std.replace(0, np.nan)
        g["amount_zscore"] = (g["amount_mean"] - roll_amount_mean) / roll_amount_std.replace(0, np.nan)

        # Velocity: change vs previous window
        g["count_pct_change"] = g["tx_count"].pct_change().replace([np.inf, -np.inf], np.nan)
        g["amount_pct_change"] = g["amount_mean"].pct_change().replace([np.inf, -np.inf], np.nan)

        # Short-term acceleration (3-window slope of tx_count)
        g["count_3h_slope"] = g["tx_count"].diff().rolling(3, min_periods=1).mean()

        feature_frames.append(g)

    feats = pd.concat(feature_frames, ignore_index=True)

    feature_cols = [
        "tx_count", "amount_sum", "amount_mean", "amount_std", "amount_max",
        "n_unique_geo", "unfamiliar_geo_frac",
        "merchant_baseline_count_mean", "merchant_baseline_amount_mean",
        "count_zscore", "amount_zscore",
        "count_pct_change", "amount_pct_change", "count_3h_slope",
    ]

    # Fill NaNs (early rows with insufficient history) with neutral values
    for c in feature_cols:
        feats[c] = feats[c].replace([np.inf, -np.inf], np.nan)
        feats[c] = feats[c].fillna(0.0)

    feats.attrs["feature_cols"] = feature_cols
    return feats


if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import OUT

    tx = pd.read_csv(f"{OUT}/transactions.csv", parse_dates=["timestamp"])
    feats = build_features(tx)
    feats.to_csv(f"{OUT}/features.csv", index=False)
    print(f"Built feature table: {feats.shape[0]:,} merchant-hour windows, {len(feats.attrs['feature_cols'])} features")
    print(f"Positive window rate: {feats.is_fraud_spike.mean():.4%}")
    print(feats[feats.attrs["feature_cols"] + ["is_fraud_spike"]].describe().T[["mean", "std", "min", "max"]])
