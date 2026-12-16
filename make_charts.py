"""
make_charts.py
----------------
Generates the two visuals you'll actually want in the pitch deck:
    1. SHAP summary plot - global feature importance (which signals drive
       the model's decisions overall)
    2. Cost vs. threshold curve - visually justifies WHY the cost-optimal
       threshold was chosen instead of the "default" 0.5 cutoff
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
import xgboost as xgb

from config import OUT, FEATURE_COLS


def plot_shap_summary():
    feats = pd.read_csv(f"{OUT}/features.csv", parse_dates=["hour_bucket"])
    feature_cols = FEATURE_COLS

    model = xgb.XGBClassifier()
    model.load_model(f"{OUT}/xgb_model.json")

    cutoff = feats["hour_bucket"].quantile(0.80)
    test_df = feats[feats["hour_bucket"] >= cutoff]
    X_test = test_df[feature_cols]

    from model.train_model import compute_shap_values

    _, shap_values = compute_shap_values(model, X_test)

    plt.figure()
    shap.summary_plot(shap_values, X_test, show=False, plot_size=(9, 6))
    plt.tight_layout()
    plt.savefig(f"{OUT}/shap_summary.png", dpi=150)
    plt.close()
    print(f"Saved {OUT}/shap_summary.png")


def plot_cost_curve():
    cost_table = pd.read_csv(f"{OUT}/cost_threshold_sweep.csv")

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(cost_table["threshold"], cost_table["total_cost_inr"], color="crimson", linewidth=1.5, label="Total expected cost (INR)")
    ax1.set_xlabel("Classification threshold")
    ax1.set_ylabel("Total expected cost (INR)", color="crimson")
    ax1.tick_params(axis="y", labelcolor="crimson")

    best_idx = cost_table["total_cost_inr"].idxmin()
    best_t = cost_table.loc[best_idx, "threshold"]
    best_cost = cost_table.loc[best_idx, "total_cost_inr"]
    ax1.scatter([best_t], [best_cost], color="black", zorder=5, s=60, label=f"Cost-optimal t={best_t}")
    ax1.annotate(f"  optimal\n  t={best_t}", (best_t, best_cost))

    ax2 = ax1.twinx()
    ax2.plot(cost_table["threshold"], cost_table["precision"], color="steelblue", linestyle="--", label="Precision")
    ax2.plot(cost_table["threshold"], cost_table["recall"], color="seagreen", linestyle="--", label="Recall")
    ax2.set_ylabel("Precision / Recall")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper center")

    plt.title("Cost vs. Threshold — why we don't use the default 0.5 cutoff")
    plt.tight_layout()
    plt.savefig(f"{OUT}/cost_vs_threshold.png", dpi=150)
    plt.close()
    print(f"Saved {OUT}/cost_vs_threshold.png")


if __name__ == "__main__":
    plot_shap_summary()
    plot_cost_curve()
