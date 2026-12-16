"""
baseline_comparison.py
------------------------
Compares three approaches on the IDENTICAL held-out test set, using the
IDENTICAL cost-based evaluation methodology as train_model.py, so the
comparison is apples-to-apples:

    1. Isolation Forest  - unsupervised anomaly detection (doesn't see
       labels at all during training; a natural "what if we had no
       labeled fraud data yet" baseline)
    2. LightGBM          - supervised gradient boosting, same feature set
       as XGBoost, to isolate "does the specific library/algorithm matter"
    3. XGBoost           - the model used in the main pipeline

Why this matters for the pitch: a single model's numbers in isolation
don't tell a judge whether XGBoost was the right choice or just the only
one tried. This answers that directly.
"""

import json

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix,
)

from config import OUT, FEATURE_COLS
from model.train_model import (
    time_based_train_val_test_split, pick_threshold_by_cost, heuristic_3x_predict,
    COST_PER_FALSE_POSITIVE, COST_PER_FALSE_NEGATIVE, COST_PER_TRUE_POSITIVE_REVIEW,
)


def cost_of(y_true, preds):
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    cost = (fp * COST_PER_FALSE_POSITIVE
            + fn * COST_PER_FALSE_NEGATIVE
            + tp * COST_PER_TRUE_POSITIVE_REVIEW)
    return cost, tp, fp, fn, tn


def eval_row(name, y_true, proba, threshold):
    preds = (proba >= threshold).astype(int)
    cost, tp, fp, fn, tn = cost_of(y_true, preds)
    return {
        "model": name,
        "threshold": round(float(threshold), 6),
        "precision": round(precision_score(y_true, preds, zero_division=0), 4),
        "recall": round(recall_score(y_true, preds, zero_division=0), 4),
        "f1": round(f1_score(y_true, preds, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, proba), 4) if y_true.nunique() > 1 else None,
        "pr_auc": round(average_precision_score(y_true, proba), 4) if y_true.nunique() > 1 else None,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "total_cost_inr": int(cost),
    }


def run_comparison(feats: pd.DataFrame):
    feats.attrs["feature_cols"] = FEATURE_COLS
    train_df, val_df, test_df, val_cutoff, test_cutoff = time_based_train_val_test_split(feats)

    X_train, y_train = train_df[FEATURE_COLS], train_df["is_fraud_spike"]
    X_val, y_val = val_df[FEATURE_COLS], val_df["is_fraud_spike"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["is_fraud_spike"]

    results = []

    # ---- 0. Simple heuristic rule (NO ML at all) ----
    heuristic_flag = heuristic_3x_predict(test_df)
    cost, tp, fp, fn, tn = cost_of(y_test, heuristic_flag)
    results.append({
        "model": "Simple heuristic rule (no ML)",
        "threshold": "n/a (binary rule)",
        "precision": round(precision_score(y_test, heuristic_flag, zero_division=0), 4),
        "recall": round(recall_score(y_test, heuristic_flag, zero_division=0), 4),
        "f1": round(f1_score(y_test, heuristic_flag, zero_division=0), 4),
        "roc_auc": None,
        "pr_auc": None,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "total_cost_inr": int(cost),
    })

    # ---- 1. Isolation Forest (unsupervised - ignores y_train entirely) ----
    contamination = max(0.001, min(0.05, y_train.mean() * 3))
    iso = IsolationForest(
        n_estimators=300, contamination=contamination, random_state=42, n_jobs=-1
    )
    iso.fit(X_train)
    # Fit min/max scaling on validation scores and select threshold on validation only
    raw_val = -iso.decision_function(X_val)
    raw_min, raw_max = float(raw_val.min()), float(raw_val.max())
    iso_proba_val = np.clip((raw_val - raw_min) / (raw_max - raw_min + 1e-9), 0.0, 1.0)
    raw_test = -iso.decision_function(X_test)
    iso_proba_test = np.clip((raw_test - raw_min) / (raw_max - raw_min + 1e-9), 0.0, 1.0)
    _, iso_best = pick_threshold_by_cost(y_val, iso_proba_val)
    results.append(eval_row("IsolationForest (unsupervised)", y_test, iso_proba_test, iso_best["threshold"]))

    # ---- 2. Logistic Regression (linear supervised baseline, standardized) ----
    lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
    )
    lr.fit(X_train, y_train)
    lr_proba_val = lr.predict_proba(X_val)[:, 1]
    lr_proba_test = lr.predict_proba(X_test)[:, 1]
    _, lr_best = pick_threshold_by_cost(y_val, lr_proba_val)
    results.append(eval_row("LogisticRegression (supervised)", y_test, lr_proba_test, lr_best["threshold"]))

    # ---- 3. LightGBM (supervised, same features) ----
    # Diagnosed strictly on Train/Val: extreme scale_pos_weight (~475) with
    # min_child_samples=5 causes leaf-wise gradient instability (val PR-AUC
    # collapsed to 0.065, diverging after iter 2). Unweighted logloss with
    # min_child_samples=20, subsample_freq=1, and early stopping on validation
    # restores well-calibrated probabilities (val PR-AUC 0.864), letting the
    # cost-optimal threshold sweep handle the FN:FP asymmetry cleanly.
    n_pos = max(1, y_train.sum())
    n_neg = len(y_train) - n_pos
    lgbm = lgb.LGBMClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.05,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        min_child_samples=20, random_state=42, verbose=-1,
    )
    lgbm.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    lgbm_proba_val = lgbm.predict_proba(X_val)[:, 1]
    lgbm_proba_test = lgbm.predict_proba(X_test)[:, 1]
    _, lgbm_best = pick_threshold_by_cost(y_val, lgbm_proba_val)
    results.append(eval_row("LightGBM (supervised)", y_test, lgbm_proba_test, lgbm_best["threshold"]))

    # ---- 3. XGBoost (the main pipeline's model) ----
    xgb_model = xgb.XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=n_neg / n_pos, eval_metric="aucpr", random_state=42,
    )
    xgb_model.fit(X_train, y_train)
    xgb_proba_val = xgb_model.predict_proba(X_val)[:, 1]
    xgb_proba_test = xgb_model.predict_proba(X_test)[:, 1]
    _, xgb_best = pick_threshold_by_cost(y_val, xgb_proba_val)
    results.append(eval_row("XGBoost (main pipeline)", y_test, xgb_proba_test, xgb_best["threshold"]))

    return pd.DataFrame(results), test_cutoff


def plot_baseline_comparison():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(f"{OUT}/baseline_comparison.csv")
    naive_cost = int((df.iloc[0]["tp"] + df.iloc[0]["fn"]) * COST_PER_FALSE_NEGATIVE)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    colors = ["#7f7f7f", "#d62728", "#9467bd", "#ff7f0e", "#2ca02c"]
    axes[0].barh(df["model"], df["total_cost_inr"], color=colors)
    axes[0].axvline(naive_cost, color="black", linestyle="--", label=f"Do-nothing cost (INR {naive_cost:,})")
    axes[0].set_xlabel("Total expected cost (INR, lower is better)")
    axes[0].set_title("Cost comparison across models")
    axes[0].legend(fontsize=8)

    x = range(len(df))
    width = 0.35
    axes[1].bar([i - width/2 for i in x], df["precision"], width, label="Precision", color="steelblue")
    axes[1].bar([i + width/2 for i in x], df["recall"], width, label="Recall", color="seagreen")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels([m.split(" ")[0] for m in df["model"]], rotation=15)
    axes[1].set_title("Precision / Recall at each model's cost-optimal threshold")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"{OUT}/baseline_comparison.png", dpi=150)
    plt.close()
    print(f"Saved {OUT}/baseline_comparison.png")


if __name__ == "__main__":
    feats = pd.read_csv(f"{OUT}/features.csv", parse_dates=["hour_bucket"])
    comparison_df, cutoff = run_comparison(feats)

    comparison_df.to_csv(f"{OUT}/baseline_comparison.csv", index=False)
    with open(f"{OUT}/baseline_comparison.json", "w") as f:
        json.dump(comparison_df.to_dict(orient="records"), f, indent=2)

    print(f"Train/test split cutoff: {cutoff}\n")
    print(comparison_df.to_string(index=False))

    naive_cost = int((comparison_df.iloc[0]["tp"] + comparison_df.iloc[0]["fn"]) * COST_PER_FALSE_NEGATIVE)
    print(f"\nDo-nothing baseline cost (catch zero fraud): INR {naive_cost:,}")
    for _, row in comparison_df.iterrows():
        savings = naive_cost - row["total_cost_inr"]
        pct = savings / naive_cost * 100 if naive_cost else 0
        print(f"  {row['model']:35s} cost=INR {row['total_cost_inr']:>8,}  "
              f"savings={pct:5.1f}%  precision={row['precision']:.3f}  recall={row['recall']:.3f}")

    plot_baseline_comparison()
