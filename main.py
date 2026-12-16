"""
main.py
--------
End-to-end pipeline runner for the Fraud-Spike Detector + Triage Agent.

    generate_data -> build_features -> train_model -> SHAP explain
        -> simple triage (bootstrap) -> derive severity bands
        -> build merchant/category history -> ADAPTIVE re-triage

Run: python3 main.py
Produces everything under outputs/, including a plain-text summary you
can lift straight into the README or summary report.

Runs BOTH triage agents automatically, in the only order that makes
sense: the simple agent (agent/triage_agent.py) runs first as a
bootstrap pass, since the adaptive agent (agent/adaptive_triage_agent.py)
needs merchant/category track records to reason over - and those track
records are built FROM resolved outcomes, which don't exist until
something has already triaged the alerts once. This mirrors how a real
system would actually accumulate history over time. No manual multi-script
sequencing required - one run of main.py produces both.
"""

import json
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))


from data.generate_data import generate_transactions
from features.feature_engineering import build_features
from model.train_model import (
    train, pick_threshold_by_cost, evaluate, compute_shap, top_shap_reasons,
    heuristic_3x_predict,
)
from agent.triage_agent import triage_all_spikes

OUT = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUT, exist_ok=True)


def main():
    print("=" * 70)
    print("STEP 1/6: Generating synthetic transaction data")
    print("=" * 70)
    tx, spikes, merchants = generate_transactions()
    tx.to_csv(f"{OUT}/transactions.csv", index=False)
    spikes.to_csv(f"{OUT}/spike_windows.csv", index=False)
    merchants.to_csv(f"{OUT}/merchants.csv", index=False)
    print(f"  {len(tx):,} transactions | {tx.merchant_id.nunique()} merchants | "
          f"{len(spikes)} injected fraud windows")

    print("\n" + "=" * 70)
    print("STEP 2/6: Feature engineering (leakage-safe rolling baselines)")
    print("=" * 70)
    feats = build_features(tx)
    feature_cols = feats.attrs["feature_cols"]
    feats.to_csv(f"{OUT}/features.csv", index=False)
    # Reload from CSV so main.py and all standalone scripts operate on bit-identical floats
    import pandas as pd
    feats = pd.read_csv(f"{OUT}/features.csv", parse_dates=["hour_bucket"])
    feats.attrs["feature_cols"] = feature_cols
    print(f"  {len(feats):,} merchant-hour windows | {len(feature_cols)} features "
          f"| positive rate {feats.is_fraud_spike.mean():.4%}")

    print("\n" + "=" * 70)
    print("STEP 3/6: Training XGBoost detector (3-way chronological Train/Val/Test split)")
    print("=" * 70)
    (
        model, feature_cols,
        X_train, y_train,
        X_val, y_val, proba_val,
        X_test, y_test, proba_test,
        val_cutoff, test_cutoff,
    ) = train(feats)
    # Threshold is selected strictly on VALIDATION, then evaluated untouched on TEST
    cost_table, best_row = pick_threshold_by_cost(y_val, proba_val)
    metrics, preds = evaluate(y_test, proba_test, best_row["threshold"])
    model.save_model(f"{OUT}/xgb_model.json")
    cost_table.to_csv(f"{OUT}/cost_threshold_sweep.csv", index=False)
    with open(f"{OUT}/eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    # Explicit cost comparison against all reference baselines on the identical untouched test set
    import numpy as np
    test_df_full = feats.loc[X_test.index]
    n_test = len(y_test)
    m_no_det, _ = evaluate(y_test, np.zeros(n_test), 0.5)
    m_flag_all, _ = evaluate(y_test, np.ones(n_test), 0.5)
    heur_preds = heuristic_3x_predict(test_df_full).astype(float)
    m_heur, _ = evaluate(y_test, heur_preds, 0.5)
    m_t05, _ = evaluate(y_test, proba_test, 0.5)

    cost_baselines = {
        "no_detection": {
            "total_cost_inr": m_no_det["total_expected_cost_inr"],
            "precision": m_no_det["precision"], "recall": m_no_det["recall"],
            "confusion_matrix": m_no_det["confusion_matrix"],
        },
        "flag_everything": {
            "total_cost_inr": m_flag_all["total_expected_cost_inr"],
            "precision": m_flag_all["precision"], "recall": m_flag_all["recall"],
            "confusion_matrix": m_flag_all["confusion_matrix"],
        },
        "heuristic_3x_rule": {
            "total_cost_inr": m_heur["total_expected_cost_inr"],
            "precision": m_heur["precision"], "recall": m_heur["recall"],
            "confusion_matrix": m_heur["confusion_matrix"],
        },
        "xgboost_threshold_0.5": {
            "total_cost_inr": m_t05["total_expected_cost_inr"],
            "precision": m_t05["precision"], "recall": m_t05["recall"],
            "confusion_matrix": m_t05["confusion_matrix"],
        },
        "xgboost_val_optimal": {
            "threshold": float(best_row["threshold"]),
            "total_cost_inr": metrics["total_expected_cost_inr"],
            "precision": metrics["precision"], "recall": metrics["recall"],
            "confusion_matrix": metrics["confusion_matrix"],
            "cost_reduction_vs_no_detection_pct": round(
                (1 - metrics["total_expected_cost_inr"] / max(1, m_no_det["total_expected_cost_inr"])) * 100, 2
            ),
            "cost_reduction_vs_flag_everything_pct": round(
                (1 - metrics["total_expected_cost_inr"] / max(1, m_flag_all["total_expected_cost_inr"])) * 100, 2
            ),
            "cost_reduction_vs_heuristic_3x_pct": round(
                (1 - metrics["total_expected_cost_inr"] / max(1, m_heur["total_expected_cost_inr"])) * 100, 2
            ),
            "cost_reduction_vs_threshold_0.5_pct": round(
                (1 - metrics["total_expected_cost_inr"] / max(1, m_t05["total_expected_cost_inr"])) * 100, 2
            ),
        },
    }
    with open(f"{OUT}/cost_baselines.json", "w") as f:
        json.dump(cost_baselines, f, indent=2)
    print(f"  Split: train={len(X_train):,} val={len(X_val):,} test={len(X_test):,} "
          f"(val_cutoff={val_cutoff}, test_cutoff={test_cutoff})")
    print(f"  Val-selected threshold={best_row['threshold']:.3f}")
    print(f"  Precision={metrics['precision']:.3f}  Recall={metrics['recall']:.3f}  "
          f"F1={metrics['f1']:.3f}  ROC-AUC={metrics['roc_auc']:.3f}  PR-AUC={metrics['pr_auc']:.3f}")
    print(f"  Expected cost with model: INR {metrics['total_expected_cost_inr']:,}  "
          f"vs. do-nothing: INR {metrics['naive_no_model_cost_inr']:,}")

    print("\n" + "=" * 70)
    print("STEP 4/6: SHAP explainability on flagged windows")
    print("=" * 70)
    import numpy as np
    explainer, shap_values = compute_shap(model, X_test, feature_cols)
    flagged_idx = np.where(preds == 1)[0]
    test_reset = X_test.reset_index(drop=True)
    test_meta = feats.loc[X_test.index, ["merchant_id", "hour_bucket", "is_fraud_spike"]].reset_index(drop=True)

    explained_rows = []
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
    print(f"  Explained {len(explained_rows)} flagged windows")

    print("\n" + "=" * 70)
    print("STEP 5/6: Running SIMPLE triage agent (bootstrap - no history yet)")
    print("=" * 70)
    results = triage_all_spikes(f"{OUT}/flagged_spikes_explained.json")
    with open(f"{OUT}/triaged_alerts.json", "w") as f:
        json.dump(results, f, indent=2)

    sev_counts, correct_by_sev = {}, {}
    for r in results:
        sev_counts[r["severity"]] = sev_counts.get(r["severity"], 0) + 1
        if r["true_label"] == 1:
            correct_by_sev[r["severity"]] = correct_by_sev.get(r["severity"], 0) + 1
    print(f"  Severity breakdown: {sev_counts}")
    print(f"  True fraud caught per bucket: {correct_by_sev}")

    print("\n" + "=" * 70)
    print("STEP 6/6: Deriving severity bands + building history + ADAPTIVE re-triage")
    print("=" * 70)
    print("  (The adaptive agent needs a track record to reason over - this bootstraps")
    print("   it from the simple agent's own outcomes, same way a real system would")
    print("   accumulate history as analysts resolve alerts over time.)")

    from agent.derive_severity_bands import derive_bands
    bands = derive_bands(feats, model)
    with open(f"{OUT}/severity_bands.json", "w") as f:
        json.dump(bands, f, indent=2)
    print(f"  Derived severity bands from cost-optimal threshold: {bands}")

    from agent.merchant_history import build_history_from_flags, build_category_history_from_flags
    merchant_to_category = dict(zip(merchants.merchant_id, merchants.category))
    full_history, per_alert_history = build_history_from_flags(explained_rows)
    full_cat_history, per_alert_cat_history = build_category_history_from_flags(explained_rows, merchant_to_category)
    with open(f"{OUT}/merchant_history.json", "w") as f:
        json.dump(full_history, f, indent=2)
    with open(f"{OUT}/category_history.json", "w") as f:
        json.dump(full_cat_history, f, indent=2)
    print(f"  Built history for {len(full_history)} merchants, {len(full_cat_history)} categories")

    # Adaptive agent must be built AFTER severity_bands.json exists on disk
    # (it loads bands at import time) - reload the module fresh to pick up
    # the just-written file rather than any stale cached import.
    import importlib
    import agent.adaptive_triage_agent as ata
    importlib.reload(ata)

    adaptive_app = ata.build_adaptive_graph()
    adaptive_results = []
    flags_sorted = sorted(explained_rows, key=lambda f: f["hour_bucket"])
    for spike, hist_snap, cat_snap in zip(flags_sorted, per_alert_history, per_alert_cat_history):
        cat = merchant_to_category.get(spike["merchant_id"], "unknown")
        init_state = {
            "spike": spike,
            "merchant_history": {spike["merchant_id"]: hist_snap["history_before_this_alert"]},
            "category_history": {cat: cat_snap["category_history_before_this_alert"]},
            "merchant_category": cat,
            "base_severity": "", "severity": "", "action": "", "alert_draft": "",
            "audit_trail": [], "reasoning_notes": [], "_explanation_text": "",
            "_history_record": {}, "_category_record": {},
        }
        final_state = adaptive_app.invoke(init_state)
        adaptive_results.append({
            "merchant_id": spike["merchant_id"], "category": cat,
            "hour_bucket": spike["hour_bucket"], "fraud_score": spike["fraud_score"],
            "true_label": spike.get("true_label"),
            "base_severity": final_state["base_severity"],
            "advisory_severity": final_state["advisory_severity"],
            "severity": final_state["severity"],
            "advisory_only": True,
            "adjusted": final_state["base_severity"] != final_state["advisory_severity"],
            "action": final_state["action"], "reasoning_notes": final_state["reasoning_notes"],
        })
    with open(f"{OUT}/adaptive_triaged_alerts.json", "w") as f:
        json.dump(adaptive_results, f, indent=2)

    n_adjusted = sum(1 for r in adaptive_results if r["adjusted"])
    print(f"  Adaptive agent adjusted {n_adjusted}/{len(adaptive_results)} alerts "
          f"({n_adjusted/len(adaptive_results):.1%}) based on merchant/category history")
    print("  Full breakdown available via: python3 agent/adaptive_triage_agent.py")

    # ---- Final report ----
    report_lines = [
        "FRAUD-SPIKE DETECTOR + TRIAGE AGENT — RESULTS SUMMARY",
        "=" * 55,
        "",
        f"Dataset: {len(tx):,} transactions, {tx.merchant_id.nunique()} merchants, "
        f"{len(spikes)} injected fraud spikes + benign hard-negative spikes",
        f"Feature table: {len(feats):,} merchant-hour windows, {len(feature_cols)} engineered features",
        f"Train/Val/Test split: chronological (val >= {val_cutoff}, test >= {test_cutoff}; zero threshold leakage)",
        "",
        "UNTOUCHED HELD-OUT TEST METRICS (val-selected threshold = {:.3f})".format(best_row["threshold"]),
        "-" * 55,
        f"Precision: {metrics['precision']:.3f}",
        f"Recall:    {metrics['recall']:.3f}",
        f"F1:        {metrics['f1']:.3f}",
        f"ROC-AUC:   {metrics['roc_auc']:.3f}",
        f"PR-AUC:    {metrics['pr_auc']:.3f}",
        f"Confusion matrix: {metrics['confusion_matrix']}",
        "",
        "FALSE-POSITIVE COST ANALYSIS",
        "-" * 55,
        f"Cost per false positive (unnecessary review): INR {15}",
        f"Cost per false negative (missed fraud): INR {2500}",
        f"Total expected cost (with model): INR {metrics['total_expected_cost_inr']:,}",
        f"Total cost if no model deployed:  INR {metrics['naive_no_model_cost_inr']:,}",
        f"Net savings: INR {metrics['naive_no_model_cost_inr'] - metrics['total_expected_cost_inr']:,} "
        f"({(1 - metrics['total_expected_cost_inr']/max(1,metrics['naive_no_model_cost_inr']))*100:.1f}% cost reduction)",
        "",
        "TRIAGE AGENT ROUTING",
        "-" * 55,
        f"Total flagged windows: {len(results)}",
        f"Severity breakdown: {sev_counts}",
        f"True fraud caught per severity bucket: {correct_by_sev}",
        "",
        "NOTE ON HONESTY: this dataset includes 'benign_flash_sale' hard negatives",
        "(legitimate demand surges with count spikes but normal amount/geo) that are",
        "NEVER labeled fraud. Precision/recall above reflect the model's ability to",
        "tell these apart from real fraud spikes, not just detect 'any spike'.",
        "",
        "ADAPTIVE AGENT (history-based reasoning)",
        "-" * 55,
        f"Alerts adjusted from base severity: {n_adjusted}/{len(adaptive_results)} ({n_adjusted/len(adaptive_results):.1%})",
        f"Severity bands (derived from cost-optimal threshold): {bands['medium_floor']} / {bands['high_floor']:.3f} / {bands['critical_floor']:.3f}",
        "Full precision breakdown of the adaptive layer: run python3 agent/adaptive_triage_agent.py",
        "(known limitation: category-level cold-start fallback covers only a small",
        "fraction of cold-start alerts on this synthetic benchmark - see README.md)",
    ]
    report = "\n".join(report_lines)
    with open(f"{OUT}/RESULTS_SUMMARY.txt", "w") as f:
        f.write(report)

    print("\n" + "=" * 70)
    print(report)
    print("=" * 70)
    print(f"\nAll artifacts saved to: {OUT}")


if __name__ == "__main__":
    main()
