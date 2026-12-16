"""
multi_seed_validation.py
---------------------------
Every result reported elsewhere in this project (precision/recall,
ablation, cross-validation, cost sensitivity) comes from ONE synthetic
dataset generated with seed=42. Cross-validation tests stability across
different TIME SPLITS of that one dataset - it does NOT test whether the
results would look similar if the data were regenerated from scratch
with a different random seed. This does that: regenerates the full
dataset -> features -> model -> evaluation pipeline for 3 different
seeds and reports whether the headline numbers hold up.

This is slower than everything else in the project (full data
generation + feature engineering + training, 3x), so it's kept as a
separate, optional script rather than part of main.py's default run.
"""

import json
import time

import pandas as pd
import xgboost as xgb

from config import OUT, FEATURE_COLS
from data.generate_data import generate_transactions
from features.feature_engineering import build_features
from model.train_model import time_based_train_val_test_split, pick_threshold_by_cost, evaluate

SEEDS = [42, 7, 123]


def run_for_seed(seed: int) -> dict:
    t0 = time.time()
    tx, spikes, merchants = generate_transactions(seed=seed)
    feats = build_features(tx)
    feats.attrs["feature_cols"] = FEATURE_COLS

    train_df, val_df, test_df, _, _ = time_based_train_val_test_split(feats)
    X_train, y_train = train_df[FEATURE_COLS], train_df["is_fraud_spike"]
    X_val, y_val = val_df[FEATURE_COLS], val_df["is_fraud_spike"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["is_fraud_spike"]

    n_pos = max(1, y_train.sum())
    n_neg = len(y_train) - n_pos
    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=n_neg / n_pos, eval_metric="aucpr", random_state=seed,
    )
    model.fit(X_train, y_train)
    proba_val = model.predict_proba(X_val)[:, 1]
    proba_test = model.predict_proba(X_test)[:, 1]

    _, best_row = pick_threshold_by_cost(y_val, proba_val)
    metrics, preds = evaluate(y_test, proba_test, best_row["threshold"])

    elapsed = time.time() - t0
    return {
        "seed": seed,
        "n_transactions": len(tx),
        "n_spike_windows": len(spikes),
        "positive_rate": round(feats["is_fraud_spike"].mean(), 5),
        "threshold": best_row["threshold"],
        "precision": round(metrics["precision"], 4),
        "recall": round(metrics["recall"], 4),
        "f1": round(metrics["f1"], 4),
        "roc_auc": round(metrics["roc_auc"], 4),
        "pr_auc": round(metrics["pr_auc"], 4),
        "total_cost_inr": metrics["total_expected_cost_inr"],
        "naive_cost_inr": metrics["naive_no_model_cost_inr"],
        "cost_savings_pct": round(
            (1 - metrics["total_expected_cost_inr"] / max(1, metrics["naive_no_model_cost_inr"])) * 100, 1
        ),
        "elapsed_sec": round(elapsed, 1),
    }


if __name__ == "__main__":
    results = []
    for seed in SEEDS:
        print(f"\n{'='*60}\nRunning full pipeline for seed={seed}...\n{'='*60}")
        r = run_for_seed(seed)
        results.append(r)
        print(json.dumps(r, indent=2))

    df = pd.DataFrame(results)
    df.to_csv(f"{OUT}/multi_seed_validation.csv", index=False)

    summary = {}
    for col in ["precision", "recall", "f1", "roc_auc", "pr_auc", "cost_savings_pct"]:
        summary[col] = {
            "mean": round(float(df[col].mean()), 4),
            "std": round(float(df[col].std()), 4),
            "min": round(float(df[col].min()), 4),
            "max": round(float(df[col].max()), 4),
        }
    with open(f"{OUT}/multi_seed_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}\nSUMMARY ACROSS {len(SEEDS)} INDEPENDENT DATA GENERATIONS\n{'='*60}")
    print(df.to_string(index=False))
    print("\nMean ± std across seeds:")
    for metric, stats in summary.items():
        print(f"  {metric:20s} {stats['mean']:>8} ± {stats['std']:<8} (range: {stats['min']} - {stats['max']})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    x = range(len(df))
    axes[0].bar(x, df["precision"], width=0.35, label="Precision", color="steelblue")
    axes[0].bar([i + 0.35 for i in x], df["recall"], width=0.35, label="Recall", color="seagreen")
    axes[0].set_xticks([i + 0.175 for i in x])
    axes[0].set_xticklabels([f"seed={s}" for s in df["seed"]])
    axes[0].set_title("Precision / Recall across independently\nregenerated datasets")
    axes[0].set_ylim(0, 1)
    axes[0].legend()

    axes[1].bar(x, df["cost_savings_pct"], color="crimson")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels([f"seed={s}" for s in df["seed"]])
    axes[1].set_ylabel("Cost savings vs. do-nothing (%)")
    axes[1].set_title("Cost savings across independently\nregenerated datasets")
    axes[1].set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig(f"{OUT}/multi_seed_validation.png", dpi=150)
    plt.close()
    print(f"\nSaved {OUT}/multi_seed_validation.png")
