"""
ablation_study.py
--------------------
Answers the question a technical judge/reviewer will actually ask:
"which features are doing the work, and how do you know?"

Retrains the XGBoost detector with each FEATURE GROUP removed (not
individual features - grouped ablation is more interpretable and more
honest, since individual features within a group are often correlated
and removing just one tells you little) and reports the change in the
SAME cost-based evaluation used everywhere else in this project.

Feature groups:
    velocity   - tx_count, count_zscore, count_pct_change, count_3h_slope,
                 merchant_baseline_count_mean
    amount     - amount_sum, amount_mean, amount_std, amount_max,
                 amount_zscore, amount_pct_change, merchant_baseline_amount_mean
    geo        - n_unique_geo, unfamiliar_geo_frac
    baseline_relative - the merchant-specific rolling baselines and
                 z-scores specifically (as opposed to raw same-window
                 stats) - tests whether "relative to this merchant's own
                 history" actually matters vs. just using raw counts/amounts

Also reports a "raw-only" run (only tx_count/amount_mean/amount_sum,
no engineered features at all) as a floor baseline.
"""

import json

import pandas as pd
import xgboost as xgb

from config import OUT, FEATURE_COLS as ALL_FEATURES
from model.train_model import (
    time_based_train_val_test_split,
    pick_threshold_by_cost,
    evaluate,
)

FEATURE_GROUPS = {
    "velocity": ["tx_count", "count_zscore", "count_pct_change", "count_3h_slope",
                 "merchant_baseline_count_mean"],
    "amount": ["amount_sum", "amount_mean", "amount_std", "amount_max",
               "amount_zscore", "amount_pct_change", "merchant_baseline_amount_mean"],
    "geo": ["n_unique_geo", "unfamiliar_geo_frac"],
    "baseline_relative": ["merchant_baseline_count_mean", "merchant_baseline_amount_mean",
                           "count_zscore", "amount_zscore"],
}

RAW_ONLY_FEATURES = ["tx_count", "amount_mean", "amount_sum"]


def train_and_eval(feats: pd.DataFrame, feature_cols: list[str], label: str) -> dict:
    train_df, val_df, test_df, _, _ = time_based_train_val_test_split(feats)
    X_train, y_train = train_df[feature_cols], train_df["is_fraud_spike"]
    X_val, y_val = val_df[feature_cols], val_df["is_fraud_spike"]
    X_test, y_test = test_df[feature_cols], test_df["is_fraud_spike"]

    n_pos = max(1, y_train.sum())
    n_neg = len(y_train) - n_pos
    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=n_neg / n_pos, eval_metric="aucpr", random_state=42,
    )
    model.fit(X_train, y_train)
    proba_val = model.predict_proba(X_val)[:, 1]
    proba_test = model.predict_proba(X_test)[:, 1]

    _, best_row = pick_threshold_by_cost(y_val, proba_val)
    metrics, _ = evaluate(y_test, proba_test, best_row["threshold"])

    return {
        "config": label,
        "n_features": len(feature_cols),
        "precision": round(metrics["precision"], 4),
        "recall": round(metrics["recall"], 4),
        "f1": round(metrics["f1"], 4),
        "roc_auc": round(metrics["roc_auc"], 4),
        "pr_auc": round(metrics["pr_auc"], 4),
        "total_cost_inr": metrics["total_expected_cost_inr"],
    }


def run_ablation(feats: pd.DataFrame) -> pd.DataFrame:
    results = []

    # 1. Full feature set (reference point)
    full_result = train_and_eval(feats, ALL_FEATURES, "FULL (all features)")
    results.append(full_result)

    # 2. Remove each feature group, one at a time
    for group_name, group_cols in FEATURE_GROUPS.items():
        remaining = [c for c in ALL_FEATURES if c not in group_cols]
        r = train_and_eval(feats, remaining, f"minus {group_name}")
        r["cost_delta_vs_full_inr"] = r["total_cost_inr"] - full_result["total_cost_inr"]
        r["cost_pct_change"] = round(
            (r["total_cost_inr"] - full_result["total_cost_inr"]) / full_result["total_cost_inr"] * 100, 1
        )
        results.append(r)

    # 3. Raw-only floor baseline (no engineered features at all)
    raw_result = train_and_eval(feats, RAW_ONLY_FEATURES, "RAW-ONLY (no engineering)")
    raw_result["cost_delta_vs_full_inr"] = raw_result["total_cost_inr"] - full_result["total_cost_inr"]
    raw_result["cost_pct_change"] = round(
        (raw_result["total_cost_inr"] - full_result["total_cost_inr"]) / full_result["total_cost_inr"] * 100, 1
    )
    results.append(raw_result)

    df = pd.DataFrame(results)
    df["cost_delta_vs_full_inr"] = df["cost_delta_vs_full_inr"].fillna(0).astype(int)
    return df


def plot_ablation(df: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_df = df[df["config"] != "FULL (all features)"].copy()
    full_cost = df.loc[df["config"] == "FULL (all features)", "total_cost_inr"].iloc[0]

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["crimson" if v > 0 else "seagreen" for v in plot_df["cost_pct_change"]]
    bars = ax.barh(plot_df["config"], plot_df["cost_pct_change"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Change in total cost vs. full feature set (%)\n(positive = worse, negative = better)")
    ax.set_title(f"Feature ablation — impact of removing each group\n(full-feature cost: INR {full_cost:,})")

    for bar, val in zip(bars, plot_df["cost_pct_change"]):
        ax.text(val + (1 if val >= 0 else -1), bar.get_y() + bar.get_height()/2,
                f"{val:+.1f}%", va="center", ha="left" if val >= 0 else "right", fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{OUT}/ablation_study.png", dpi=150)
    plt.close()
    print(f"Saved {OUT}/ablation_study.png")


if __name__ == "__main__":
    feats = pd.read_csv(f"{OUT}/features.csv", parse_dates=["hour_bucket"])
    feats.attrs["feature_cols"] = ALL_FEATURES

    ablation_df = run_ablation(feats)
    ablation_df.to_csv(f"{OUT}/ablation_study.csv", index=False)
    with open(f"{OUT}/ablation_study.json", "w") as f:
        json.dump(ablation_df.to_dict(orient="records"), f, indent=2)

    print(ablation_df.to_string(index=False))
    plot_ablation(ablation_df)

    print("\n--- Interpretation ---")
    for _, row in ablation_df.iterrows():
        if row["config"] == "FULL (all features)":
            continue
        direction = "HURTS" if row["cost_pct_change"] > 0 else "HELPS (removal reduces cost)"
        print(f"  Removing '{row['config'].replace('minus ', '')}': "
              f"{direction} — cost changes by {row['cost_pct_change']:+.1f}%")
