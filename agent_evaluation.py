"""
agent_evaluation.py
-------------------
Quantitative evaluation comparing, on the untouched held-out test set:
    (a) Model-only severity (base_severity from validation-derived bands)
    (b) Model + history-aware adaptive LangGraph agent (final severity)

Ground-truth definition of "correct" vs "harmful" severity adjustment:
    - Downgrade (severity < base_severity):
        * CORRECT if true_label == 0 (false positive moved to lower-friction queue)
        * HARMFUL if true_label == 1 (true fraud wrongly downgraded)
    - Escalation (severity > base_severity):
        * CORRECT if true_label == 1 (true fraud promoted to faster/stricter tier)
        * HARMFUL if true_label == 0 (false positive wrongly escalated)

Operational routing expected cost (explicit, documented assumptions):
    Because the adaptive agent re-routes severity among already-flagged alerts
    rather than suppressing alerts, binary detection cost (FN=2500, FP=15, TP=15)
    is identical for (a) and (b). To measure the operational impact of tiering,
    we also evaluate an explicit tiered routing cost model (INR per flagged alert):
        - critical (AUTO_HOLD_AND_ESCALATE):
            TP -> INR 15  (immediate hold prevents loss; review cost only)
            FP -> INR 150 (high merchant friction from wrongful payout hold)
        - high (ESCALATE_TO_ANALYST, 1hr SLA):
            TP -> INR 250 (review + small partial loss during 1hr SLA)
            FP -> INR 25  (priority analyst review cost)
        - medium (QUEUE_FOR_BATCH_REVIEW):
            TP -> INR 900 (delayed batch review allows partial fraud loss)
            FP -> INR 15  (standard batch review cost)

Bootstrap 95% confidence intervals (2,000 resamples, seed=42) are computed
for paired differences (adaptive_agent - model_only) across alerts.
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import OUT

SEVERITY_RANK = {"medium": 0, "high": 1, "critical": 2}

# Tiered operational routing costs (INR per flagged alert)
TIER_COST_TP = {"critical": 15, "high": 250, "medium": 900}
TIER_COST_FP = {"critical": 150, "high": 25, "medium": 15}


def classify_adjustment(base_sev: str, final_sev: str, true_label: int) -> str:
    """
    Classify a single alert's severity change against ground-truth true_label.
    Returns one of: 'unchanged', 'correct_downgrade', 'harmful_downgrade',
    'correct_escalation', 'harmful_escalation'.
    """
    b_rank = SEVERITY_RANK[base_sev]
    f_rank = SEVERITY_RANK[final_sev]
    if f_rank == b_rank:
        return "unchanged"
    if f_rank < b_rank:
        return "correct_downgrade" if true_label == 0 else "harmful_downgrade"
    return "correct_escalation" if true_label == 1 else "harmful_escalation"


def compute_alert_routing_cost(severity: str, true_label: int) -> int:
    return TIER_COST_TP[severity] if true_label == 1 else TIER_COST_FP[severity]


def _precision_for_tiers(severities: np.ndarray, labels: np.ndarray, tiers: set[str]) -> float:
    mask = np.isin(severities, list(tiers))
    n = int(mask.sum())
    if n == 0:
        return float("nan")
    return float(labels[mask].sum() / n)


def evaluate_agent_alerts(alerts: list[dict], n_bootstrap: int = 2000, seed: int = 42) -> dict:
    """Run full paired evaluation of model-only vs. adaptive agent on test alerts."""
    df = pd.DataFrame(alerts)
    df["true_label"] = df["true_label"].astype(int)
    # Evaluate the counterfactual impact of applying the agent's history-aware
    # suggestion (advisory_severity) vs. retaining model-only base_severity.
    agent_col = "advisory_severity" if "advisory_severity" in df.columns else "severity"
    df["outcome"] = [
        classify_adjustment(b, f, y)
        for b, f, y in zip(df["base_severity"], df[agent_col], df["true_label"])
    ]
    df["base_routing_cost"] = [
        compute_alert_routing_cost(b, y)
        for b, y in zip(df["base_severity"], df["true_label"])
    ]
    df["agent_routing_cost"] = [
        compute_alert_routing_cost(f, y)
        for f, y in zip(df[agent_col], df["true_label"])
    ]

    counts = df["outcome"].value_counts().to_dict()
    correct_down = int(counts.get("correct_downgrade", 0))
    harmful_down = int(counts.get("harmful_downgrade", 0))
    correct_esc = int(counts.get("correct_escalation", 0))
    harmful_esc = int(counts.get("harmful_escalation", 0))
    unchanged = int(counts.get("unchanged", 0))

    total_changes = correct_down + harmful_down + correct_esc + harmful_esc
    total_correct = correct_down + correct_esc
    total_harmful = harmful_down + harmful_esc

    base_sev = df["base_severity"].values
    agent_sev = df[agent_col].values
    labels = df["true_label"].values

    high_tiers = {"high", "critical"}
    base_high_prec = _precision_for_tiers(base_sev, labels, high_tiers)
    agent_high_prec = _precision_for_tiers(agent_sev, labels, high_tiers)
    base_crit_prec = _precision_for_tiers(base_sev, labels, {"critical"})
    agent_crit_prec = _precision_for_tiers(agent_sev, labels, {"critical"})

    base_cost = int(df["base_routing_cost"].sum())
    agent_cost = int(df["agent_routing_cost"].sum())

    # Paired bootstrap 95% CIs (resampling alerts with replacement)
    rng = np.random.default_rng(seed)
    n = len(df)
    diff_high_prec = []
    diff_crit_prec = []
    diff_routing_cost = []
    diff_net_correct_rate = []

    base_costs_arr = df["base_routing_cost"].values
    agent_costs_arr = df["agent_routing_cost"].values
    correct_vec = df["outcome"].isin(["correct_downgrade", "correct_escalation"]).astype(int).values
    harmful_vec = df["outcome"].isin(["harmful_downgrade", "harmful_escalation"]).astype(int).values

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        b_s = base_sev[idx]
        a_s = agent_sev[idx]
        y_s = labels[idx]

        bh = _precision_for_tiers(b_s, y_s, high_tiers)
        ah = _precision_for_tiers(a_s, y_s, high_tiers)
        if not (np.isnan(bh) or np.isnan(ah)):
            diff_high_prec.append(ah - bh)

        bc = _precision_for_tiers(b_s, y_s, {"critical"})
        ac = _precision_for_tiers(a_s, y_s, {"critical"})
        if not (np.isnan(bc) or np.isnan(ac)):
            diff_crit_prec.append(ac - bc)

        diff_routing_cost.append(float(agent_costs_arr[idx].sum() - base_costs_arr[idx].sum()))
        diff_net_correct_rate.append(float((correct_vec[idx].sum() - harmful_vec[idx].sum()) / n))

    def _ci(vals: list[float], digits: int = 4) -> list[float]:
        if not vals:
            return [None, None]
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [round(float(lo), digits), round(float(hi), digits)]

    # Load binary detection cost from eval_metrics.json for transparency
    binary_cost_inr = None
    eval_path = os.path.join(OUT, "eval_metrics.json")
    if os.path.exists(eval_path):
        with open(eval_path) as f:
            binary_cost_inr = json.load(f).get("total_expected_cost_inr")

    summary = {
        "definition_of_correct": {
            "downgrade": "Correct if true_label == 0 (false positive moved to lower-friction tier); harmful if true_label == 1 (true fraud wrongly downgraded).",
            "escalation": "Correct if true_label == 1 (true fraud promoted to faster/stricter tier); harmful if true_label == 0 (false positive wrongly escalated).",
        },
        "n_flagged_test_alerts": int(n),
        "n_true_fraud_in_flagged": int(labels.sum()),
        "n_false_positives_in_flagged": int(n - labels.sum()),
        "severity_changes": {
            "unchanged": unchanged,
            "total_changes": total_changes,
            "correct_changes": total_correct,
            "harmful_changes": total_harmful,
            "change_accuracy": round(total_correct / total_changes, 4) if total_changes else None,
            "correct_downgrades": correct_down,
            "harmful_downgrades_fraud_wrongly_downgraded": harmful_down,
            "correct_escalations": correct_esc,
            "harmful_escalations": harmful_esc,
        },
        "model_only": {
            "severity_distribution": {k: int((base_sev == k).sum()) for k in ("medium", "high", "critical")},
            "high_plus_critical_count": int(np.isin(base_sev, list(high_tiers)).sum()),
            "high_plus_critical_precision": round(base_high_prec, 4),
            "critical_count": int((base_sev == "critical").sum()),
            "critical_precision": round(base_crit_prec, 4) if not np.isnan(base_crit_prec) else None,
            "binary_detection_cost_inr": binary_cost_inr,
            "tiered_routing_cost_inr": base_cost,
        },
        "adaptive_agent": {
            "severity_distribution": {k: int((agent_sev == k).sum()) for k in ("medium", "high", "critical")},
            "high_plus_critical_count": int(np.isin(agent_sev, list(high_tiers)).sum()),
            "high_plus_critical_precision": round(agent_high_prec, 4),
            "critical_count": int((agent_sev == "critical").sum()),
            "critical_precision": round(agent_crit_prec, 4) if not np.isnan(agent_crit_prec) else None,
            "binary_detection_cost_inr": binary_cost_inr,
            "tiered_routing_cost_inr": agent_cost,
        },
        "differences_agent_minus_model_only": {
            "n_bootstrap": n_bootstrap,
            "high_plus_critical_precision_diff": round(agent_high_prec - base_high_prec, 4),
            "high_plus_critical_precision_diff_ci95": _ci(diff_high_prec, 4),
            "critical_precision_diff": (
                round(agent_crit_prec - base_crit_prec, 4)
                if not (np.isnan(agent_crit_prec) or np.isnan(base_crit_prec))
                else None
            ),
            "critical_precision_diff_ci95": _ci(diff_crit_prec, 4),
            "tiered_routing_cost_diff_inr": agent_cost - base_cost,
            "tiered_routing_cost_diff_ci95_inr": _ci(diff_routing_cost, 1),
            "net_correct_minus_harmful_rate": round((total_correct - total_harmful) / n, 4),
            "net_correct_minus_harmful_rate_ci95": _ci(diff_net_correct_rate, 4),
        },
        "tiered_routing_cost_assumptions_inr": {
            "tp": TIER_COST_TP,
            "fp": TIER_COST_FP,
        },
    }
    return summary


if __name__ == "__main__":
    alerts_path = os.path.join(OUT, "adaptive_triaged_alerts.json")
    with open(alerts_path) as f:
        alerts = json.load(f)

    result = evaluate_agent_alerts(alerts, n_bootstrap=2000, seed=42)

    out_json = os.path.join(OUT, "agent_evaluation.json")
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)

    # Also save a compact comparison table as CSV
    rows = [
        {
            "system": "Model-only severity",
            "high_plus_critical_count": result["model_only"]["high_plus_critical_count"],
            "high_plus_critical_precision": result["model_only"]["high_plus_critical_precision"],
            "critical_count": result["model_only"]["critical_count"],
            "critical_precision": result["model_only"]["critical_precision"],
            "binary_detection_cost_inr": result["model_only"]["binary_detection_cost_inr"],
            "tiered_routing_cost_inr": result["model_only"]["tiered_routing_cost_inr"],
        },
        {
            "system": "Model + Adaptive Agent",
            "high_plus_critical_count": result["adaptive_agent"]["high_plus_critical_count"],
            "high_plus_critical_precision": result["adaptive_agent"]["high_plus_critical_precision"],
            "critical_count": result["adaptive_agent"]["critical_count"],
            "critical_precision": result["adaptive_agent"]["critical_precision"],
            "binary_detection_cost_inr": result["adaptive_agent"]["binary_detection_cost_inr"],
            "tiered_routing_cost_inr": result["adaptive_agent"]["tiered_routing_cost_inr"],
        },
    ]
    out_csv = os.path.join(OUT, "agent_evaluation.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    print(json.dumps(result, indent=2))
    print(f"\nSaved {out_json} and {out_csv}")
