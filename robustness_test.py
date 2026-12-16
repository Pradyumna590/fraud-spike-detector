"""
robustness_test.py
------------------
Stress-tests the ALREADY-TRAINED XGBoost detector (outputs/xgb_model.json)
at its validation-selected operating threshold (outputs/severity_bands.json)
WITHOUT retraining, across four harder out-of-distribution / degraded test
scenarios:

    1. baseline_clean         - standard test distribution (seed=101)
    2. subtler_spikes         - weaker fraud amplitudes (velocity 15-40 vs 30-90,
                                amount 2.5-5x vs 6-15x, geo 4-12 vs 10-30)
    3. more_benign_flash_sales - 4x more benign flash-sale hard negatives with
                                stronger velocity surges (25-75 extra tx)
    4. label_noise            - realistic delayed/noisy chargeback labels
                                (10% of fraud windows missed, 0.1% benign flipped)
    5. shifted_fraud_patterns - distribution shift toward geo-heavy and combined
                                "low-and-slow" hybrid spikes (moderate count +
                                moderate amount + moderate foreign geo)

Outputs:
    outputs/robustness_test.csv
    outputs/robustness_test.json
    outputs/robustness_test.png
"""

import json
import os
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import OUT, FEATURE_COLS
from data.generate_data import _merchant_profiles
from features.feature_engineering import build_features
from model.train_model import evaluate, time_based_train_val_test_split


def generate_stress_transactions(
    scenario: str,
    n_merchants: int = 100,
    n_days: int = 40,
    spike_rate: float = 0.02,
    seed: int = 101,
) -> pd.DataFrame:
    """Generate synthetic transactions under a specific stress scenario."""
    rng = np.random.default_rng(seed)
    all_geo = [
        "Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai", "Pune",
        "Kolkata", "Ahmedabad", "Jaipur", "Lucknow", "Unknown-VPN-Exit",
    ]
    merchants = _merchant_profiles(n_merchants, rng)
    start_date = datetime(2026, 3, 1)

    benign_rate = spike_rate * 6.0 if scenario == "more_benign_flash_sales" else spike_rate * 1.5

    tx_rows = []
    for _, m in merchants.iterrows():
        for day in range(n_days):
            day_date = start_date + timedelta(days=day)
            n_tx_today = max(1, int(rng.poisson(m.base_daily_count)))

            inject_spike = rng.random() < spike_rate
            inject_benign = (not inject_spike) and (rng.random() < benign_rate)
            spike_type = None
            sh_start = sh_end = None

            if inject_spike:
                if scenario == "shifted_fraud_patterns":
                    spike_type = rng.choice(["velocity", "amount", "geo", "hybrid"], p=[0.10, 0.15, 0.45, 0.30])
                else:
                    spike_type = rng.choice(["velocity", "amount", "geo"], p=[0.45, 0.35, 0.20])
                sh_start = int(rng.integers(0, 20))
                sh_end = min(24, sh_start + int(rng.integers(1, 4)))

            hours = rng.integers(0, 24, size=n_tx_today)
            for h in hours:
                in_spike = inject_spike and (sh_start <= h < sh_end)
                amount = rng.normal(m.base_amount_mean, m.base_amount_std)
                tx_rows.append({
                    "merchant_id": m.merchant_id,
                    "category": m.category,
                    "timestamp": day_date + timedelta(hours=int(h), minutes=int(rng.integers(0, 60))),
                    "amount": round(max(10, amount), 2),
                    "geo": rng.choice(m.home_geo),
                    "is_fraud_spike": 1 if in_spike else 0,
                    "spike_type": spike_type if in_spike else "none",
                })

            if inject_spike:
                if spike_type == "velocity":
                    extra_n = int(rng.integers(15, 40) if scenario == "subtler_spikes" else rng.integers(30, 90))
                    for _ in range(extra_n):
                        h = int(rng.integers(sh_start, sh_end))
                        amount = rng.normal(m.base_amount_mean, m.base_amount_std * 0.5)
                        tx_rows.append({
                            "merchant_id": m.merchant_id, "category": m.category,
                            "timestamp": day_date + timedelta(hours=h, minutes=int(rng.integers(0, 60))),
                            "amount": round(max(10, amount), 2), "geo": rng.choice(m.home_geo),
                            "is_fraud_spike": 1, "spike_type": "velocity",
                        })
                elif spike_type == "amount":
                    extra_n = int(rng.integers(3, 10) if scenario == "subtler_spikes" else rng.integers(5, 15))
                    mult = rng.uniform(2.5, 5.0) if scenario == "subtler_spikes" else rng.uniform(6.0, 15.0)
                    for _ in range(extra_n):
                        h = int(rng.integers(sh_start, sh_end))
                        amount = m.base_amount_mean * mult * rng.uniform(0.8, 1.2)
                        tx_rows.append({
                            "merchant_id": m.merchant_id, "category": m.category,
                            "timestamp": day_date + timedelta(hours=h, minutes=int(rng.integers(0, 60))),
                            "amount": round(max(10, amount), 2), "geo": rng.choice(m.home_geo),
                            "is_fraud_spike": 1, "spike_type": "amount",
                        })
                elif spike_type == "geo":
                    extra_n = int(rng.integers(4, 12) if scenario == "subtler_spikes" else rng.integers(10, 30))
                    foreign_geo = [g for g in all_geo if g not in m.home_geo]
                    for _ in range(extra_n):
                        h = int(rng.integers(sh_start, sh_end))
                        amount = rng.normal(m.base_amount_mean, m.base_amount_std)
                        tx_rows.append({
                            "merchant_id": m.merchant_id, "category": m.category,
                            "timestamp": day_date + timedelta(hours=h, minutes=int(rng.integers(0, 60))),
                            "amount": round(max(10, amount), 2), "geo": rng.choice(foreign_geo),
                            "is_fraud_spike": 1, "spike_type": "geo",
                        })
                elif spike_type == "hybrid":
                    # Shifted low-and-slow hybrid: moderate count + moderate amount + partial foreign geo
                    extra_n = int(rng.integers(10, 25))
                    foreign_geo = [g for g in all_geo if g not in m.home_geo]
                    for _ in range(extra_n):
                        h = int(rng.integers(sh_start, sh_end))
                        amount = m.base_amount_mean * rng.uniform(2.2, 4.0)
                        g_choice = rng.choice(foreign_geo) if rng.random() < 0.35 else rng.choice(m.home_geo)
                        tx_rows.append({
                            "merchant_id": m.merchant_id, "category": m.category,
                            "timestamp": day_date + timedelta(hours=h, minutes=int(rng.integers(0, 60))),
                            "amount": round(max(10, amount), 2), "geo": g_choice,
                            "is_fraud_spike": 1, "spike_type": "hybrid",
                        })
            elif inject_benign:
                bh_start = int(rng.integers(0, 20))
                bh_end = min(24, bh_start + int(rng.integers(1, 4)))
                extra_n = int(
                    rng.integers(25, 75) if scenario == "more_benign_flash_sales" else rng.integers(20, 60)
                )
                for _ in range(extra_n):
                    h = int(rng.integers(bh_start, bh_end))
                    amount = rng.normal(m.base_amount_mean, m.base_amount_std)
                    tx_rows.append({
                        "merchant_id": m.merchant_id, "category": m.category,
                        "timestamp": day_date + timedelta(hours=h, minutes=int(rng.integers(0, 60))),
                        "amount": round(max(10, amount), 2), "geo": rng.choice(m.home_geo),
                        "is_fraud_spike": 0, "spike_type": "benign_flash_sale",
                    })

    return pd.DataFrame(tx_rows).sort_values(["merchant_id", "timestamp"]).reset_index(drop=True)


def run_stress_tests() -> pd.DataFrame:
    model = xgb.XGBClassifier()
    model.load_model(os.path.join(OUT, "xgb_model.json"))

    with open(os.path.join(OUT, "severity_bands.json")) as f:
        threshold = float(json.load(f)["t_star_binary_threshold"])

    scenarios = [
        ("baseline_clean", "Clean test distribution (seed=101)", 101),
        ("subtler_spikes", "Subtler spikes (weaker velocity/amount/geo)", 102),
        ("more_benign_flash_sales", "4x benign flash sales (harder negatives)", 103),
        ("label_noise", "Label noise (10% FN missed, 0.1% benign flipped)", 104),
        ("shifted_fraud_patterns", "Shifted fraud mix (geo-heavy + low-and-slow hybrid)", 105),
    ]

    rows = []
    for key, desc, seed in scenarios:
        tx = generate_stress_transactions(
            scenario="baseline_clean" if key == "label_noise" else key,
            seed=seed,
        )
        feats = build_features(tx)
        # Evaluate only on the final 35% of windows so rolling baselines have warmed up
        _, _, eval_df, _, _ = time_based_train_val_test_split(feats, val_frac=0.15, test_frac=0.35)

        X_eval = eval_df[FEATURE_COLS]
        y_eval = eval_df["is_fraud_spike"].copy().reset_index(drop=True)

        if key == "label_noise":
            rng = np.random.default_rng(seed)
            pos_idx = np.where(y_eval.values == 1)[0]
            neg_idx = np.where(y_eval.values == 0)[0]
            flip_pos = rng.choice(pos_idx, size=max(1, int(len(pos_idx) * 0.10)), replace=False)
            flip_neg = rng.choice(neg_idx, size=max(1, int(len(neg_idx) * 0.001)), replace=False)
            y_eval.iloc[flip_pos] = 0
            y_eval.iloc[flip_neg] = 1

        proba = model.predict_proba(X_eval)[:, 1]
        metrics, _ = evaluate(y_eval, proba, threshold)

        naive_cost = metrics["naive_no_model_cost_inr"]
        total_cost = metrics["total_expected_cost_inr"]
        savings_pct = round((1 - total_cost / max(1, naive_cost)) * 100, 1)

        rows.append({
            "scenario": key,
            "description": desc,
            "n_windows": len(X_eval),
            "n_positives": int(y_eval.sum()),
            "threshold_used": threshold,
            "pr_auc": round(metrics["pr_auc"], 4),
            "roc_auc": round(metrics["roc_auc"], 4),
            "precision": round(metrics["precision"], 4),
            "recall": round(metrics["recall"], 4),
            "f1": round(metrics["f1"], 4),
            "total_cost_inr": total_cost,
            "no_detection_cost_inr": naive_cost,
            "cost_reduction_vs_no_detection_pct": savings_pct,
        })

    return pd.DataFrame(rows)


def plot_stress_results(df: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(df))
    w = 0.25

    axes[0].bar(x - w, df["pr_auc"], w, label="PR-AUC", color="#4f46e5")
    axes[0].bar(x, df["precision"], w, label="Precision", color="steelblue")
    axes[0].bar(x + w, df["recall"], w, label="Recall", color="seagreen")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["scenario"], rotation=20, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Existing XGBoost Model Under Stress (No Retraining)")
    axes[0].legend()

    colors = ["#2ca02c"] + ["#d97706"] * (len(df) - 1)
    axes[1].barh(df["scenario"], df["total_cost_inr"], color=colors)
    axes[1].set_xlabel("Total expected cost (INR, lower is better)")
    axes[1].set_title("Expected Cost by Stress Scenario")
    axes[1].invert_yaxis()

    plt.tight_layout()
    out_png = os.path.join(OUT, "robustness_test.png")
    plt.savefig(out_png, dpi=150)
    plt.close()
    print(f"Saved {out_png}")


if __name__ == "__main__":
    df = run_stress_tests()
    out_csv = os.path.join(OUT, "robustness_test.csv")
    out_json = os.path.join(OUT, "robustness_test.json")
    df.to_csv(out_csv, index=False)
    with open(out_json, "w") as f:
        json.dump(df.to_dict(orient="records"), f, indent=2)

    print(df[["scenario", "pr_auc", "precision", "recall", "total_cost_inr", "cost_reduction_vs_no_detection_pct"]].to_string(index=False))
    plot_stress_results(df)
