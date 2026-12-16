"""
multi_seed_comparison.py
------------------------
Compares four detection methods across 10 freshly generated synthetic data
seeds (1001..1010, completely separate from the main seed=42 dataset):

    1. 3x heuristic rule (no ML)
    2. Logistic Regression (StandardScaler + balanced class_weight)
    3. LightGBM (unweighted logloss + min_child_samples=20 + val early stopping)
    4. XGBoost (main pipeline configuration)

For every seed, each method uses the IDENTICAL 3-way chronological
Train (65%) / Validation (15%) / Test (20%) split, selects its cost-optimal
threshold strictly on Validation, and is evaluated untouched on Test.

Reports per-method mean, std, and paired 95% bootstrap CIs (vs. XGBoost and
vs. 3x rule) for total cost (INR), precision, recall, and PR-AUC.

Outputs:
    outputs/multi_seed_comparison.csv
    outputs/multi_seed_comparison.json
"""

import json
import os
import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import OUT, FEATURE_COLS
from data.generate_data import generate_transactions
from features.feature_engineering import build_features
from model.train_model import (
    COST_PER_FALSE_NEGATIVE,
    COST_PER_FALSE_POSITIVE,
    COST_PER_TRUE_POSITIVE_REVIEW,
    heuristic_3x_predict,
    pick_threshold_by_cost,
    time_based_train_val_test_split,
)

SEEDS = list(range(2001, 2011))  # 10 fresh seeds (distinct from seed=42 and 1001-1010)


def _eval_method(name: str, seed: int, y_true: pd.Series, proba: np.ndarray | None, preds: np.ndarray, threshold) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    cost = int(
        fp * COST_PER_FALSE_POSITIVE
        + fn * COST_PER_FALSE_NEGATIVE
        + tp * COST_PER_TRUE_POSITIVE_REVIEW
    )
    pr_auc = (
        float(average_precision_score(y_true, proba))
        if (proba is not None and y_true.nunique() > 1)
        else float("nan")
    )
    return {
        "seed": seed,
        "method": name,
        "threshold": threshold,
        "total_cost_inr": cost,
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "pr_auc": pr_auc,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def run_seed(seed: int) -> list[dict]:
    tx, _, _ = generate_transactions(n_merchants=120, n_days=50, seed=seed)
    feats = build_features(tx)
    train_df, val_df, test_df, _, _ = time_based_train_val_test_split(feats)

    X_train, y_train = train_df[FEATURE_COLS], train_df["is_fraud_spike"]
    X_val, y_val = val_df[FEATURE_COLS], val_df["is_fraud_spike"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["is_fraud_spike"]

    rows = []

    # 1. 3x heuristic rule (no ML)
    heur_preds = heuristic_3x_predict(test_df)
    rows.append(_eval_method("3x_rule", seed, y_test, None, heur_preds, None))

    # 2. Logistic Regression
    lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed),
    )
    lr.fit(X_train, y_train)
    lr_val = lr.predict_proba(X_val)[:, 1]
    lr_test = lr.predict_proba(X_test)[:, 1]
    _, lr_best = pick_threshold_by_cost(y_val, lr_val)
    lr_t = float(lr_best["threshold"])
    rows.append(_eval_method("logistic_regression", seed, y_test, lr_test, (lr_test >= lr_t).astype(int), lr_t))

    # 3. LightGBM (fixed: unweighted logloss + min_child_samples=20 + val early stopping)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lgbm = lgb.LGBMClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.05,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            min_child_samples=20, random_state=seed, verbose=-1,
        )
        lgbm.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
    lgbm_val = lgbm.predict_proba(X_val)[:, 1]
    lgbm_test = lgbm.predict_proba(X_test)[:, 1]
    _, lgbm_best = pick_threshold_by_cost(y_val, lgbm_val)
    lgbm_t = float(lgbm_best["threshold"])
    rows.append(_eval_method("lightgbm", seed, y_test, lgbm_test, (lgbm_test >= lgbm_t).astype(int), lgbm_t))

    # 4. XGBoost
    n_pos = max(1, y_train.sum())
    n_neg = len(y_train) - n_pos
    xgb_model = xgb.XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=n_neg / n_pos, eval_metric="aucpr", random_state=seed,
    )
    xgb_model.fit(X_train, y_train)
    xgb_val = xgb_model.predict_proba(X_val)[:, 1]
    xgb_test = xgb_model.predict_proba(X_test)[:, 1]
    _, xgb_best = pick_threshold_by_cost(y_val, xgb_val)
    xgb_t = float(xgb_best["threshold"])
    rows.append(_eval_method("xgboost", seed, y_test, xgb_test, (xgb_test >= xgb_t).astype(int), xgb_t))

    return rows


def paired_bootstrap_ci(diffs: np.ndarray, n_boot: int = 5000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    means = [float(diffs[rng.integers(0, n, size=n)].mean()) for _ in range(n_boot)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def summarize_results(df: pd.DataFrame) -> dict:
    methods = ["3x_rule", "logistic_regression", "lightgbm", "xgboost"]
    metrics = ["total_cost_inr", "precision", "recall", "pr_auc"]

    per_method = {}
    for m in methods:
        sub = df[df["method"] == m]
        per_method[m] = {}
        for col in metrics:
            vals = sub[col].dropna()
            if len(vals) == 0:
                per_method[m][col] = {"mean": None, "std": None}
            else:
                per_method[m][col] = {
                    "mean": round(float(vals.mean()), 4),
                    "std": round(float(vals.std(ddof=1)), 4),
                }

    # Paired differences across the exact same 10 seeds:
    # (method - xgboost) and (method - 3x_rule)
    paired_vs_xgboost = {}
    paired_vs_3x_rule = {}
    xgb_df = df[df["method"] == "xgboost"].sort_values("seed").reset_index(drop=True)
    rule_df = df[df["method"] == "3x_rule"].sort_values("seed").reset_index(drop=True)

    for m in methods:
        m_df = df[df["method"] == m].sort_values("seed").reset_index(drop=True)
        if m != "xgboost":
            paired_vs_xgboost[f"{m}_minus_xgboost"] = {}
            for col in metrics:
                if m_df[col].isna().any() or xgb_df[col].isna().any():
                    paired_vs_xgboost[f"{m}_minus_xgboost"][col] = None
                    continue
                diffs = (m_df[col] - xgb_df[col]).values
                paired_vs_xgboost[f"{m}_minus_xgboost"][col] = {
                    "mean_diff": round(float(diffs.mean()), 4),
                    "ci95": paired_bootstrap_ci(diffs),
                }
        if m != "3x_rule":
            paired_vs_3x_rule[f"{m}_minus_3x_rule"] = {}
            for col in ["total_cost_inr", "precision", "recall"]:
                diffs = (m_df[col] - rule_df[col]).values
                paired_vs_3x_rule[f"{m}_minus_3x_rule"][col] = {
                    "mean_diff": round(float(diffs.mean()), 4),
                    "ci95": paired_bootstrap_ci(diffs),
                }

    return {
        "n_seeds": len(SEEDS),
        "seeds": SEEDS,
        "per_method_mean_std": per_method,
        "paired_95ci_vs_xgboost": paired_vs_xgboost,
        "paired_95ci_vs_3x_rule": paired_vs_3x_rule,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Multi-seed model comparison")
    parser.add_argument("--start-seed", type=int, default=2001)
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--out-prefix", type=str, default="multi_seed_comparison")
    parser.add_argument(
        "--pool-with",
        type=str,
        default=None,
        help="Optional path to another multi-seed CSV to pool with for a 20-seed summary.",
    )
    args = parser.parse_args()

    seeds = list(range(args.start_seed, args.start_seed + args.n_seeds))
    SEEDS[:] = seeds

    all_rows = []
    for s in seeds:
        print(f"Running seed {s}...")
        all_rows.extend(run_seed(s))

    df = pd.DataFrame(all_rows)
    out_csv = os.path.join(OUT, f"{args.out_prefix}.csv")
    out_json = os.path.join(OUT, f"{args.out_prefix}.json")
    df.to_csv(out_csv, index=False)

    summary = summarize_results(df)
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n--- {len(seeds)}-Seed Summary ({seeds[0]}-{seeds[-1]}) ---")
    print(json.dumps(summary["per_method_mean_std"], indent=2))
    print("\n--- Paired 95% CIs vs. XGBoost ---")
    print(json.dumps(summary["paired_95ci_vs_xgboost"], indent=2))
    print(f"\nSaved {out_csv} and {out_json}")

    if args.pool_with and os.path.exists(args.pool_with):
        other_df = pd.read_csv(args.pool_with)
        pooled_df = pd.concat([other_df, df], ignore_index=True)
        SEEDS[:] = sorted(pooled_df["seed"].unique().tolist())
        pooled_summary = summarize_results(pooled_df)
        pool_csv = os.path.join(OUT, "multi_seed_comparison_20seeds.csv")
        pool_json = os.path.join(OUT, "multi_seed_comparison_20seeds.json")
        pooled_df.to_csv(pool_csv, index=False)
        with open(pool_json, "w") as f:
            json.dump(pooled_summary, f, indent=2)
        print(f"\n--- POOLED {len(SEEDS)}-Seed Summary ---")
        print(json.dumps(pooled_summary["per_method_mean_std"], indent=2))
        print("\n--- POOLED Paired 95% CIs vs. XGBoost ---")
        print(json.dumps(pooled_summary["paired_95ci_vs_xgboost"], indent=2))
        print("\n--- POOLED Paired 95% CIs vs. 3x Rule ---")
        print(json.dumps(pooled_summary["paired_95ci_vs_3x_rule"], indent=2))
        print(f"\nSaved {pool_csv} and {pool_json}")
