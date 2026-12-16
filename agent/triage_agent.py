"""
triage_agent.py
-----------------
A thin LangGraph agent sitting on top of the XGBoost detector.

Purpose: the model produces a probability score - it does NOT decide what
to DO about a flagged spike, and it doesn't produce something a human risk
analyst can act on in 5 seconds. This agent closes that gap:

    ingest -> explain -> assess_severity -> draft_alert -> route -> (END)

Design choices:
    - Every routing decision is bounded and rule-based (no free-floating
      LLM autonomy over money-affecting actions), matching the buildathon's
      cross-track requirement: "Every money action explainable, bounded
      and gated. Show the audit trail."
    - The alert draft is currently template-based (no external LLM call),
      so this runs fully offline/deterministically for grading - but the
      draft_alert node is written so a real LLM call (e.g. the Anthropic
      API) can be dropped in without changing the graph shape.
    - Every node appends to `state["audit_trail"]`, so the full reasoning
      chain for any decision is inspectable after the fact.
"""

import json
import os
from typing import TypedDict

from langgraph.graph import StateGraph, END


# ---------------------------------------------------------------------------
# Severity / routing policy (explicit, auditable, easy to defend in a pitch)
# ---------------------------------------------------------------------------
# Loaded from outputs/severity_bands.json when available (derived from the
# SAME cost-optimal threshold used for the binary detection decision, plus
# the empirical score distribution - see agent/derive_severity_bands.py).
# Falls back to conservative defaults if that file hasn't been generated yet,
# so this module still imports and runs standalone.
_BANDS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "severity_bands.json")
try:
    with open(_BANDS_PATH) as _f:
        _bands = json.load(_f)
    SEVERITY_THRESHOLDS = {
        "critical": _bands["critical_floor"],
        "high": _bands["high_floor"],
        "medium": _bands["medium_floor"],
    }
except FileNotFoundError:
    SEVERITY_THRESHOLDS = {"critical": 0.85, "high": 0.60, "medium": 0.30}

ROUTE_ACTIONS = {
    "critical": "AUTO_HOLD_AND_ESCALATE",
    "high": "ESCALATE_TO_ANALYST",
    "medium": "QUEUE_FOR_BATCH_REVIEW",
}


class TriageState(TypedDict):
    spike: dict                 # raw flagged spike record (merchant_id, hour_bucket, fraud_score, top_reasons)
    severity: str
    action: str
    alert_draft: str
    audit_trail: list
    _explanation_text: str


def node_ingest(state: TriageState) -> TriageState:
    trail = state.get("audit_trail", [])
    trail.append({
        "step": "ingest",
        "detail": f"Received flagged window for merchant {state['spike']['merchant_id']} "
                  f"at {state['spike']['hour_bucket']} with fraud_score={state['spike']['fraud_score']:.3f}",
    })
    state["audit_trail"] = trail
    return state


def node_explain(state: TriageState) -> TriageState:
    """Turn raw SHAP contributions into a human-readable explanation string."""
    reasons = state["spike"].get("top_reasons", [])
    human_reasons = []
    for r in reasons:
        feat = r["feature"]
        val = r["value"]
        direction = r["direction"]
        human_reasons.append(f"{feat}={val} ({direction} risk score)")

    explanation = "; ".join(human_reasons) if human_reasons else "no dominant feature identified"

    trail = state["audit_trail"]
    trail.append({"step": "explain", "detail": f"Top SHAP drivers: {explanation}"})
    state["audit_trail"] = trail
    state["_explanation_text"] = explanation
    return state


def node_assess_severity(state: TriageState) -> TriageState:
    score = state["spike"]["fraud_score"]
    if score >= SEVERITY_THRESHOLDS["critical"]:
        severity = "critical"
    elif score >= SEVERITY_THRESHOLDS["high"]:
        severity = "high"
    else:
        severity = "medium"

    state["severity"] = severity
    trail = state["audit_trail"]
    trail.append({
        "step": "assess_severity",
        "detail": f"fraud_score={score:.3f} -> severity={severity} "
                  f"(thresholds: critical>={SEVERITY_THRESHOLDS['critical']}, "
                  f"high>={SEVERITY_THRESHOLDS['high']}, medium>={SEVERITY_THRESHOLDS['medium']})",
    })
    state["audit_trail"] = trail
    return state


def node_draft_alert(state: TriageState) -> TriageState:
    """
    Template-based alert draft (deterministic, no external API dependency).
    Swap the body of this function for a real LLM call if you want richer
    natural-language narratives - the graph shape doesn't change.
    """
    spike = state["spike"]
    severity = state["severity"]
    explanation = state["_explanation_text"]

    draft = (
        f"[{severity.upper()} FRAUD-SPIKE ALERT]\n"
        f"Merchant: {spike['merchant_id']}\n"
        f"Window: {spike['hour_bucket']}\n"
        f"Fraud score: {spike['fraud_score']:.3f}\n"
        f"Ground-truth label (eval only): {spike.get('true_label', 'n/a')}\n"
        f"Primary drivers: {explanation}\n"
        f"Recommended action: {ROUTE_ACTIONS[severity]}\n"
    )

    state["alert_draft"] = draft
    trail = state["audit_trail"]
    trail.append({"step": "draft_alert", "detail": "Alert drafted from template + SHAP explanation"})
    state["audit_trail"] = trail
    return state


def node_route(state: TriageState) -> TriageState:
    action = ROUTE_ACTIONS[state["severity"]]
    state["action"] = action
    trail = state["audit_trail"]
    trail.append({"step": "route", "detail": f"Routed to action: {action}"})
    state["audit_trail"] = trail
    return state


def build_graph():
    graph = StateGraph(TriageState)
    graph.add_node("ingest", node_ingest)
    graph.add_node("explain", node_explain)
    graph.add_node("assess_severity", node_assess_severity)
    graph.add_node("draft_alert", node_draft_alert)
    graph.add_node("route", node_route)

    graph.set_entry_point("ingest")
    graph.add_edge("ingest", "explain")
    graph.add_edge("explain", "assess_severity")
    graph.add_edge("assess_severity", "draft_alert")
    graph.add_edge("draft_alert", "route")
    graph.add_edge("route", END)

    return graph.compile()


def triage_all_spikes(flagged_spikes_path: str) -> list[dict]:
    with open(flagged_spikes_path) as f:
        spikes = json.load(f)

    app = build_graph()
    results = []
    for spike in spikes:
        init_state: TriageState = {
            "spike": spike,
            "severity": "",
            "action": "",
            "alert_draft": "",
            "audit_trail": [],
            "_explanation_text": "",
        }
        final_state = app.invoke(init_state)
        results.append({
            "merchant_id": spike["merchant_id"],
            "hour_bucket": spike["hour_bucket"],
            "fraud_score": spike["fraud_score"],
            "true_label": spike.get("true_label"),
            "severity": final_state["severity"],
            "action": final_state["action"],
            "alert_draft": final_state["alert_draft"],
            "audit_trail": final_state["audit_trail"],
        })
    return results


if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import OUT

    results = triage_all_spikes(f"{OUT}/flagged_spikes_explained.json")

    with open(f"{OUT}/triaged_alerts.json", "w") as f:
        json.dump(results, f, indent=2)

    sev_counts = {}
    correct_by_sev = {}
    for r in results:
        sev_counts[r["severity"]] = sev_counts.get(r["severity"], 0) + 1
        if r["true_label"] == 1:
            correct_by_sev[r["severity"]] = correct_by_sev.get(r["severity"], 0) + 1

    print(f"Triaged {len(results)} flagged windows through the agent pipeline")
    print(f"Severity breakdown: {sev_counts}")
    print(f"True fraud caught per severity bucket: {correct_by_sev}")
    print("\n--- Example alert (first result) ---")
    print(results[0]["alert_draft"])
    print("\n--- Audit trail for that alert ---")
    for step in results[0]["audit_trail"]:
        print(f"  [{step['step']}] {step['detail']}")
