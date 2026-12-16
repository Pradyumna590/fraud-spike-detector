"""
review_cost_sweep.py
--------------------
Sweeps manual review cost (FP and TP review cost) from INR 15 to INR 300
(holding missed-fraud FN cost fixed at INR 2,500). At EVERY review cost,
each ML model's operating threshold is re-selected strictly on the
VALIDATION split and evaluated untouched on the TEST split.

Compares:
    - 3x heuristic rule (fixed binary rule)
    - Logistic Regression
    - LightGBM (unweighted + val early stopping)
    - XGBoost

Outputs:
    outputs/review_cost_sweep.csv
    outputs/review_cost_sweep.json
    outputs/review_cost_sweep.png
"""

import json
import os
import sys
import warnings

import lightgbm as lgb
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import OUT, FEATURE_COLS
from model.train_model import (
    COST_PER_FALSE_NEGATIVE,
    heuristic_3x_predict,
    pick_threshold_by_cost,
    time_based_train_val_test_split,
)

REVIEW_COSTS = [15, 30, 50, 75, 100, 150, 200, 250, 300]


def _pick_threshold_for_review_cost(y_val, proba_val, review_cost: int, fn_cost: int = COST_PER_FALSE_NEGATIVE) -> float:
    """Use every unique validation score as a candidate threshold (shared exact method)."""
    _, best_row = pick_threshold_by_cost(
        y_val, proba_val, fp_cost=review_cost, fn_cost=fn_cost, tp_cost=review_cost
    )
    return float(best_row["threshold"])


def _eval_at_cost(y_test, preds, review_cost: int, fn_cost: int = COST_PER_FALSE_NEGATIVE) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
    cost = int((fp + tp) * review_cost + fn * fn_cost)
    return {
        "total_cost_inr": cost,
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
    }


def run_review_cost_sweep(feats: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    train_df, val_df, test_df, _, _ = time_based_train_val_test_split(feats)
    X_train, y_train = train_df[FEATURE_COLS], train_df["is_fraud_spike"]
    X_val, y_val = val_df[FEATURE_COLS], val_df["is_fraud_spike"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["is_fraud_spike"]

    # Fit each model ONCE on Train (using Val only for LightGBM early stopping)
    heur_test = heuristic_3x_predict(test_df)

    lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
    )
    lr.fit(X_train, y_train)
    lr_val, lr_test = lr.predict_proba(X_val)[:, 1], lr.predict_proba(X_test)[:, 1]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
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
    lgbm_val, lgbm_test = lgbm.predict_proba(X_val)[:, 1], lgbm.predict_proba(X_test)[:, 1]

    n_pos = max(1, y_train.sum())
    n_neg = len(y_train) - n_pos
    xgb_model = xgb.XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=n_neg / n_pos, eval_metric="aucpr", random_state=42,
    )
    xgb_model.fit(X_train, y_train)
    xgb_val, xgb_test = xgb_model.predict_proba(X_val)[:, 1], xgb_model.predict_proba(X_test)[:, 1]

    rows = []
    cheapest_summary = []

    for rc in REVIEW_COSTS:
        per_rc = {}

        # 3x rule
        r_heur = _eval_at_cost(y_test, heur_test, rc)
        rows.append({"review_cost_inr": rc, "method": "3x_rule", "val_threshold": None, **r_heur})
        per_rc["3x_rule"] = r_heur["total_cost_inr"]

        # ML models: reselect threshold on VALIDATION for this review cost
        for name, p_val, p_test in [
            ("logistic_regression", lr_val, lr_test),
            ("lightgbm", lgbm_val, lgbm_test),
            ("xgboost", xgb_val, xgb_test),
        ]:
            t_star = _pick_threshold_for_review_cost(y_val, p_val, rc)
            r = _eval_at_cost(y_test, (p_test >= t_star).astype(int), rc)
            rows.append({"review_cost_inr": rc, "method": name, "val_threshold": t_star, **r})
            per_rc[name] = r["total_cost_inr"]

        winner = min(per_rc, key=per_rc.get)
        cheapest_summary.append({
            "review_cost_inr": rc,
            "cheapest_method": winner,
            "cheapest_cost_inr": per_rc[winner],
            "costs_by_method": per_rc,
        })

    return pd.DataFrame(rows), cheapest_summary


def plot_review_cost_sweep(df: pd.DataFrame, cheapest_summary: list[dict]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5.5))
    styles = {
        "3x_rule": ("3x Heuristic Rule (no ML)", "#7f7f7f", "--", "s"),
        "logistic_regression": ("Logistic Regression", "#9467bd", "-.", "^"),
        "lightgbm": ("LightGBM (fixed)", "#ff7f0e", "-", "D"),
        "xgboost": ("XGBoost", "#2ca02c", "-", "o"),
    }

    for key, (label, color, ls, marker) in styles.items():
        sub = df[df["method"] == key].sort_values("review_cost_inr")
        ax.plot(
            sub["review_cost_inr"], sub["total_cost_inr"],
            label=label, color=color, linestyle=ls, marker=marker, linewidth=2,
        )

    # Annotate cheapest method at each point along the bottom envelope
    for item in cheapest_summary:
        rc = item["review_cost_inr"]
        cost = item["cheapest_cost_inr"]
        winner = item["cheapest_method"]
        short = {"3x_rule": "3x", "logistic_regression": "LR", "lightgbm": "LGBM", "xgboost": "XGB"}[winner]
        ax.annotate(
            short, (rc, cost),
            textcoords="offset points", xytext=(0, -14),
            ha="center", fontsize=8, fontweight="bold", color="#111",
        )

    ax.set_xlabel("Manual review cost per flagged alert (INR; FN cost fixed at INR 2,500)")
    ax.set_ylabel("Total expected cost on untouched test set (INR, lower is better)")
    ax.set_title("Where Each Method Is Cheapest as Review Cost Scales (INR 15 to 300)\n(thresholds re-selected on Validation at each review cost)")
    ax.grid(alpha=0.3)
    ax.legend()

    plt.tight_layout()
    out_png = os.path.join(OUT, "review_cost_sweep.png")
    plt.savefig(out_png, dpi=150)
    plt.close()
    print(f"Saved {out_png}")


if __name__ == "__main__":
    feats = pd.read_csv(os.path.join(OUT, "features.csv"), parse_dates=["hour_bucket"])
    df, cheapest_summary = run_review_cost_sweep(feats)

    out_csv = os.path.join(OUT, "review_cost_sweep.csv")
    out_json = os.path.join(OUT, "review_cost_sweep.json")
    df.to_csv(out_csv, index=False)
    with open(out_json, "w") as f:
        json.dump(cheapest_summary, f, indent=2)

    print("Cheapest method by review cost (INR):")
    for item in cheapest_summary:
        print(f"  Review=INR {item['review_cost_inr']:3d} -> {item['cheapest_method']:20s} "
              f"(INR {item['cheapest_cost_inr']:,}) | all={item['costs_by_method']}")

    plot_review_cost_sweep(df, cheapest_summary)
