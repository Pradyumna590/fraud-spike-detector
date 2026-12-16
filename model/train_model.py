"""
train_model.py
----------------
Trains the XGBoost fraud-spike detector, evaluates it honestly on a
held-out TIME-based split (train on earlier weeks, test on later weeks -
this is closer to how the model will actually be used than a random
split, and prevents "future leaking into past" leakage), and computes:

    - Precision / Recall / F1 / ROC-AUC / PR-AUC
    - A confusion matrix
    - A false-positive COST table (this is explicitly required by the
      buildathon's Track 02 bar: "Honest metrics including false-positive
      cost" - a bare accuracy/F1 number is not enough)
    - SHAP values per flagged window, for the triage agent to use when
      drafting a human-readable alert
"""

import json

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)


# ----- Cost assumptions (documented, not hidden) ---------------------------
# These are illustrative business assumptions, made explicit so the metric
# isn't a black box. In a real deployment these would come from finance/risk.
COST_PER_FALSE_POSITIVE = 15      # INR-equivalent cost of an unnecessary
                                   # manual review / merchant friction event
COST_PER_FALSE_NEGATIVE = 2500    # average loss when a real fraud spike
                                   # is missed entirely
COST_PER_TRUE_POSITIVE_REVIEW = 15  # a caught spike still costs a review,
                                     # but avoids the much larger loss


def time_based_split(feats: pd.DataFrame, test_frac: float = 0.25):
    feats = feats.sort_values("hour_bucket")
    cutoff = feats["hour_bucket"].quantile(1 - test_frac)
    train = feats[feats["hour_bucket"] < cutoff].copy()
    test = feats[feats["hour_bucket"] >= cutoff].copy()
    return train, test, cutoff


def time_based_train_val_test_split(
    feats: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.20
):
    """
    Chronological 3-way split with zero temporal leakage:
        train: earliest (1 - val_frac - test_frac) of time
        val:   next val_frac of time  (used ONLY to select cost-optimal threshold & severity bands)
        test:  latest test_frac of time (strictly held out for final evaluation)
    """
    feats = feats.sort_values("hour_bucket")
    val_cutoff = feats["hour_bucket"].quantile(1 - val_frac - test_frac)
    test_cutoff = feats["hour_bucket"].quantile(1 - test_frac)

    train = feats[feats["hour_bucket"] < val_cutoff].copy()
    val = feats[(feats["hour_bucket"] >= val_cutoff) & (feats["hour_bucket"] < test_cutoff)].copy()
    test = feats[feats["hour_bucket"] >= test_cutoff].copy()
    return train, val, test, val_cutoff, test_cutoff


def train(feats: pd.DataFrame):
    feature_cols = feats.attrs.get("feature_cols")
    if feature_cols is None:
        feature_cols = [c for c in feats.columns if c not in
                         ("merchant_id", "hour_bucket", "is_fraud_spike")]

    train_df, val_df, test_df, val_cutoff, test_cutoff = time_based_train_val_test_split(feats)

    X_train, y_train = train_df[feature_cols], train_df["is_fraud_spike"]
    X_val, y_val = val_df[feature_cols], val_df["is_fraud_spike"]
    X_test, y_test = test_df[feature_cols], test_df["is_fraud_spike"]

    # Class imbalance handling: scale_pos_weight ~ (neg / pos) in TRAIN only
    n_pos = max(1, y_train.sum())
    n_neg = len(y_train) - n_pos
    scale_pos_weight = n_neg / n_pos

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=42,
    )
    model.fit(X_train, y_train)

    proba_val = model.predict_proba(X_val)[:, 1]
    proba_test = model.predict_proba(X_test)[:, 1]

    return (
        model, feature_cols,
        X_train, y_train,
        X_val, y_val, proba_val,
        X_test, y_test, proba_test,
        val_cutoff, test_cutoff,
    )


def heuristic_3x_predict(df: pd.DataFrame) -> np.ndarray:
    """
    Shared 3x heuristic rule (no ML): flag if tx_count > 3x merchant baseline,
    OR amount_mean > 3x merchant baseline, OR unfamiliar_geo_frac > 0.3.
    """
    return (
        (df["tx_count"] > 3 * df["merchant_baseline_count_mean"].clip(lower=1))
        | (df["amount_mean"] > 3 * df["merchant_baseline_amount_mean"].clip(lower=1))
        | (df["unfamiliar_geo_frac"] > 0.3)
    ).astype(int).values


def pick_threshold_by_cost(
    y_true,
    proba,
    thresholds=None,
    fp_cost=None,
    fn_cost=None,
    tp_cost=None,
):
    """
    Sweep candidate thresholds and pick the one minimizing TOTAL expected cost.

    When `thresholds` is None (default), evaluates EVERY unique score in `proba`
    using exact O(N log N) vectorized cumulative sums (no arbitrary 0.05 floor),
    so both reweighted and base-rate-calibrated models (e.g. unweighted LightGBM)
    are treated identically.
    """
    fp_c = COST_PER_FALSE_POSITIVE if fp_cost is None else fp_cost
    fn_c = COST_PER_FALSE_NEGATIVE if fn_cost is None else fn_cost
    tp_c = COST_PER_TRUE_POSITIVE_REVIEW if tp_cost is None else tp_cost

    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(proba, dtype=float)

    if thresholds is None:
        order = np.argsort(-p_arr, kind="mergesort")
        p_sorted = p_arr[order]
        y_sorted = y_arr[order]

        total_pos = int(y_sorted.sum())
        total_neg = len(y_sorted) - total_pos

        cum_tp = np.cumsum(y_sorted)
        cum_fp = np.cumsum(1 - y_sorted)

        # Last index of each unique score value (matches `proba >= t` exactly for ties)
        distinct_mask = np.empty(len(p_sorted), dtype=bool)
        distinct_mask[:-1] = p_sorted[:-1] != p_sorted[1:]
        distinct_mask[-1] = True
        idx = np.where(distinct_mask)[0]

        t_vals = p_sorted[idx]
        tp_vals = cum_tp[idx]
        fp_vals = cum_fp[idx]
        fn_vals = total_pos - tp_vals
        tn_vals = total_neg - fp_vals

        costs = fp_vals * fp_c + fn_vals * fn_c + tp_vals * tp_c
        pred_pos = tp_vals + fp_vals
        prec = np.where(pred_pos > 0, tp_vals / pred_pos, 0.0)
        rec = np.where(total_pos > 0, tp_vals / total_pos, 0.0)
        f1 = np.where((prec + rec) > 0, 2 * prec * rec / (prec + rec), 0.0)

        cost_table = pd.DataFrame({
            "threshold": t_vals.astype(float),
            "tp": tp_vals.astype(int),
            "fp": fp_vals.astype(int),
            "fn": fn_vals.astype(int),
            "tn": tn_vals.astype(int),
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "total_cost_inr": costs.astype(int),
        }).sort_values("threshold").reset_index(drop=True)
        best_row = cost_table.loc[cost_table["total_cost_inr"].idxmin()]
        return cost_table, best_row

    rows = []
    for t in thresholds:
        preds = (p_arr >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_arr, preds, labels=[0, 1]).ravel()
        cost = fp * fp_c + fn * fn_c + tp * tp_c
        rows.append({
            "threshold": float(t),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "precision": precision_score(y_arr, preds, zero_division=0),
            "recall": recall_score(y_arr, preds, zero_division=0),
            "f1": f1_score(y_arr, preds, zero_division=0),
            "total_cost_inr": int(cost),
        })

    cost_table = pd.DataFrame(rows)
    best_row = cost_table.loc[cost_table["total_cost_inr"].idxmin()]
    return cost_table, best_row


def evaluate(y_true, proba, best_threshold):
    preds = (proba >= best_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()

    metrics = {
        "threshold_used": float(best_threshold),
        "precision": precision_score(y_true, preds, zero_division=0),
        "recall": recall_score(y_true, preds, zero_division=0),
        "f1": f1_score(y_true, preds, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba) if y_true.nunique() > 1 else float("nan"),
        "pr_auc": average_precision_score(y_true, proba) if y_true.nunique() > 1 else float("nan"),
        "confusion_matrix": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
        "total_expected_cost_inr": int(fp * COST_PER_FALSE_POSITIVE
                                        + fn * COST_PER_FALSE_NEGATIVE
                                        + tp * COST_PER_TRUE_POSITIVE_REVIEW),
        "naive_no_model_cost_inr": int((tp + fn) * COST_PER_FALSE_NEGATIVE),  # cost if we caught NOTHING
    }
    return metrics, preds


def compute_shap_values(model, X):
    """
    Compute exact TreeSHAP values for an XGBoost model.

    Tries shap.TreeExplainer first; if an XGBoost >=3.1 / SHAP <0.50
    serialization mismatch occurs (vector-formatted base_score like '[5E-1]'),
    falls back to XGBoost's built-in exact TreeSHAP via pred_contribs=True.
    """
    try:
        explainer = shap.TreeExplainer(model)
        return explainer, explainer.shap_values(X)
    except ValueError:
        booster = model.get_booster()
        dmat = xgb.DMatrix(X)
        contribs = booster.predict(dmat, pred_contribs=True)
        # Last column is the bias term; drop it to match shap_values shape (n_samples, n_features)
        return None, contribs[:, :-1]


def compute_shap(model, X_test, feature_cols):
    return compute_shap_values(model, X_test)


def top_shap_reasons(shap_values_row, feature_cols, feature_values_row, top_k=3):
    """Return the top_k features driving THIS ROW's fraud score, human-readable."""
    contributions = list(zip(feature_cols, shap_values_row, feature_values_row))
    contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    reasons = []
    for feat, shap_val, feat_val in contributions[:top_k]:
        direction = "increased" if shap_val > 0 else "decreased"
        reasons.append({
            "feature": feat,
            "value": round(float(feat_val), 3),
            "shap_contribution": round(float(shap_val), 4),
            "direction": direction,
        })
    return reasons


if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import OUT, FEATURE_COLS

    feats = pd.read_csv(f"{OUT}/features.csv", parse_dates=["hour_bucket"])
    feats.attrs["feature_cols"] = FEATURE_COLS

    (
        model, feature_cols,
        X_train, y_train,
        X_val, y_val, proba_val,
        X_test, y_test, proba_test,
        val_cutoff, test_cutoff,
    ) = train(feats)
    print(
        f"Train windows: {len(X_train):,} | Val windows: {len(X_val):,} | "
        f"Test windows: {len(X_test):,} | Val cutoff: {val_cutoff} | Test cutoff: {test_cutoff}"
    )
    print(
        f"Train pos rate: {y_train.mean():.4%} | Val pos rate: {y_val.mean():.4%} | "
        f"Test pos rate: {y_test.mean():.4%}"
    )

    # Select threshold on VALIDATION only (never on the held-out test set)
    cost_table, best_row = pick_threshold_by_cost(y_val, proba_val)
    print("\n--- Cost-optimal threshold (selected on validation set) ---")
    print(best_row)

    metrics, preds = evaluate(y_test, proba_test, best_row["threshold"])
    print("\n--- Untouched held-out test metrics ---")
    print(json.dumps(metrics, indent=2))

    # Save artifacts for the agent layer to consume
    model.save_model(f"{OUT}/xgb_model.json")
    cost_table.to_csv(f"{OUT}/cost_threshold_sweep.csv", index=False)
    with open(f"{OUT}/eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    # SHAP explanations for every flagged (predicted positive) test window
    explainer, shap_values = compute_shap(model, X_test, feature_cols)
    flagged_idx = np.where(preds == 1)[0]

    explained_rows = []
    test_reset = X_test.reset_index(drop=True)
    test_meta = feats.loc[X_test.index, ["merchant_id", "hour_bucket", "is_fraud_spike"]].reset_index(drop=True)

    for i in flagged_idx:
        reasons = top_shap_reasons(shap_values[i], feature_cols, test_reset.iloc[i].values)
        explained_rows.append({
            "merchant_id": test_meta.iloc[i]["merchant_id"],
            "hour_bucket": str(test_meta.iloc[i]["hour_bucket"]),
            "true_label": int(test_meta.iloc[i]["is_fraud_spike"]),
            "fraud_score": float(proba_test[i]),
            "top_reasons": reasons,
        })

    with open(f"{OUT}/flagged_spikes_explained.json", "w") as f:
        json.dump(explained_rows, f, indent=2)

    print(f"\nFlagged {len(flagged_idx)} windows on the held-out test set, explanations saved.")
    print(f"Naive (do-nothing) cost would have been INR {metrics['naive_no_model_cost_inr']:,}")
    print(f"Model's total expected cost: INR {metrics['total_expected_cost_inr']:,}")
