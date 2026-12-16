"""
paysim_adapter.py
--------------------
Validates the detection methodology on PaySim - a public, widely-cited
synthetic mobile-money fraud dataset (Lopez-Rojas et al., 2016) - so the
project isn't evaluated on self-generated synthetic data alone.

IMPORTANT - you need to download this file yourself:
    PaySim is hosted on Kaggle, which this build environment cannot reach
    directly without Kaggle credentials. Get it here (free Kaggle account, ~2 min):
        https://www.kaggle.com/datasets/ealaxi/paysim1
    Download "PS_20174392719_1491204439457_log.csv" (~470MB, 6.3M rows)
    and place it at: fraud_spike_detector/data/paysim_raw.csv

What this script does differently from the main pipeline:
    PaySim is transaction-level with account-to-account transfers, not
    merchant-hour aggregates, so this is NOT a drop-in reuse of
    feature_engineering.py. Instead it builds an analogous set of
    per-ACCOUNT rolling-window features (the same underlying idea -
    deviation from an entity's own recent baseline - applied to PaySim's
    schema) and reuses the exact same cost-based evaluation methodology
    from model/train_model.py, so the RESULTS are comparable even though
    the raw features aren't identical.

    PaySim's official labels only mark CASH_OUT and TRANSFER transactions
    as potentially fraudulent (per the dataset's own documentation), so
    this script filters to those transaction types before modeling -
    exactly as most published PaySim baselines do.
"""

import os
import sys
import json

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.train_model import pick_threshold_by_cost, evaluate

RAW_PATH = os.path.join(os.path.dirname(__file__), "paysim_raw.csv")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")


def build_paysim_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Build account-level rolling features from raw PaySim transactions,
    mirroring the SAME conceptual features as the main pipeline:
    velocity vs. own baseline, amount deviation vs. own baseline, and a
    balance-consistency check that's specific to PaySim's schema (its
    balances let us detect the classic "drain the account" pattern that
    a pure amount/velocity view would miss).
    """
    df = df[df["type"].isin(["CASH_OUT", "TRANSFER"])].copy()
    df = df.sort_values(["nameOrig", "step"]).reset_index(drop=True)

    # Balance-consistency signal specific to PaySim: a transaction where the
    # sender's new balance doesn't reconcile with (old balance - amount) is
    # a known artifact PaySim's own documentation associates with fraud
    # simulation edge cases.
    expected_new_balance = df["oldbalanceOrg"] - df["amount"]
    df["balance_mismatch"] = (df["newbalanceOrig"] - expected_new_balance).abs()
    df["drains_account"] = (df["newbalanceOrig"] == 0) & (df["oldbalanceOrg"] > 0)

    feature_rows = []
    for name_orig, g in df.groupby("nameOrig"):
        g = g.sort_values("step").reset_index(drop=True)
        if len(g) < 2:
            # Single-transaction accounts: no history to build a baseline from.
            # Still scoreable, just with neutral (zero) baseline features.
            g["amount_zscore"] = 0.0
            g["time_since_last_tx"] = 0.0
        else:
            roll_mean = g["amount"].shift(1).expanding().mean()
            roll_std = g["amount"].shift(1).expanding().std()
            g["amount_zscore"] = ((g["amount"] - roll_mean) / roll_std.replace(0, np.nan)).fillna(0.0)
            g["time_since_last_tx"] = g["step"].diff().fillna(0.0)

        feature_rows.append(g)

    feats = pd.concat(feature_rows, ignore_index=True)
    feats["amount_zscore"] = feats["amount_zscore"].replace([np.inf, -np.inf], 0.0).fillna(0.0)

    feature_cols = [
        "amount", "oldbalanceOrg", "newbalanceOrig",
        "oldbalanceDest", "newbalanceDest",
        "balance_mismatch", "drains_account",
        "amount_zscore", "time_since_last_tx",
    ]
    feats["drains_account"] = feats["drains_account"].astype(int)
    return feats, feature_cols


def run(sample_frac: float | None = None):
    if not os.path.exists(RAW_PATH):
        print(f"PaySim raw file not found at {RAW_PATH}")
        print("Download it from https://www.kaggle.com/datasets/ealaxi/paysim1")
        print("and save as 'PS_20174392719_1491204439457_log.csv' -> rename to paysim_raw.csv")
        return None

    print(f"Loading PaySim data from {RAW_PATH} ...")
    df = pd.read_csv(RAW_PATH)
    if sample_frac:
        df = df.sample(frac=sample_frac, random_state=42)
    print(f"Loaded {len(df):,} raw transactions")

    feats, feature_cols = build_paysim_features(df)
    print(f"Built {len(feats):,} feature rows (CASH_OUT/TRANSFER only) with {len(feature_cols)} features")
    print(f"Fraud rate: {feats['isFraud'].mean():.4%}")

    # Time-based split using PaySim's own 'step' field (hourly index)
    cutoff = feats["step"].quantile(0.75)
    train_df = feats[feats["step"] < cutoff]
    test_df = feats[feats["step"] >= cutoff]

    import xgboost as xgb
    X_train, y_train = train_df[feature_cols], train_df["isFraud"]
    X_test, y_test = test_df[feature_cols], test_df["isFraud"]

    n_pos = max(1, y_train.sum())
    n_neg = len(y_train) - n_pos
    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=n_neg / n_pos, eval_metric="aucpr", random_state=42,
    )
    model.fit(X_train, y_train)
    proba_test = model.predict_proba(X_test)[:, 1]

    cost_table, best_row = pick_threshold_by_cost(y_test, proba_test)
    metrics, preds = evaluate(y_test, proba_test, best_row["threshold"])

    print("\n--- PaySim held-out test metrics (external validation) ---")
    print(json.dumps(metrics, indent=2))

    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/paysim_validation_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    return metrics


if __name__ == "__main__":
    # Use sample_frac=0.2 or so on first run if the full 6.3M rows are slow
    # on your machine; the fraud rate is preserved by random sampling.
    run(sample_frac=None)
