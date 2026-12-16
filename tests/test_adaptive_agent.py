"""
tests/test_adaptive_agent.py
--------------------------------
Tests the adaptive gate's conditional routing logic directly (bypassing
the full LangGraph invocation for speed/isolation), plus the LLM
alert-drafting path via a MOCKED Anthropic client - since this sandbox
has no ANTHROPIC_API_KEY to test against a real API, this at least
verifies the integration code itself (request construction, response
parsing, graceful fallback on error) is correct, rather than leaving
that code path completely unexercised.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unittest.mock import patch, MagicMock


from agent.adaptive_triage_agent import (
    adaptive_gate, build_adaptive_graph, _draft_via_llm,
    CHRONIC_FALSE_ALARM_MIN_FLAGS, CHRONIC_FALSE_ALARM_FP_RATE,
    REPEAT_OFFENDER_MIN_CONFIRMED_FRAUD,
    CATEGORY_FALLBACK_MIN_FLAGS, CATEGORY_FALLBACK_FP_RATE,
)


def _state(severity, history_record, category_record=None):
    return {
        "severity": severity,
        "_history_record": history_record,
        "_category_record": category_record or {"n_flags": 0, "fp_rate": None},
    }


# ---- adaptive_gate routing logic ----

def test_gate_downgrades_chronic_false_alarm_merchant():
    state = _state("critical", {
        "n_flags": CHRONIC_FALSE_ALARM_MIN_FLAGS,
        "n_confirmed_fraud": 0,
        "fp_rate": CHRONIC_FALSE_ALARM_FP_RATE,
    })
    assert adaptive_gate(state) == "downgrade"


def test_gate_does_not_downgrade_below_fp_rate_threshold():
    state = _state("critical", {
        "n_flags": CHRONIC_FALSE_ALARM_MIN_FLAGS,
        "n_confirmed_fraud": 0,
        "fp_rate": CHRONIC_FALSE_ALARM_FP_RATE - 0.1,  # just under the bar
    })
    assert adaptive_gate(state) == "no_adjustment"


def test_gate_does_not_downgrade_with_insufficient_flags():
    state = _state("critical", {
        "n_flags": CHRONIC_FALSE_ALARM_MIN_FLAGS - 1,  # one short
        "n_confirmed_fraud": 0,
        "fp_rate": 1.0,
    })
    assert adaptive_gate(state) == "no_adjustment"


def test_gate_never_downgrades_below_medium():
    """A merchant already at 'medium' has nowhere lower to go - gate should not fire."""
    state = _state("medium", {
        "n_flags": 5, "n_confirmed_fraud": 0, "fp_rate": 1.0,
    })
    assert adaptive_gate(state) == "no_adjustment"


def test_gate_escalates_repeat_offender():
    state = _state("high", {
        "n_flags": 5,
        "n_confirmed_fraud": REPEAT_OFFENDER_MIN_CONFIRMED_FRAUD,
        "fp_rate": 0.2,
    })
    assert adaptive_gate(state) == "escalate"


def test_gate_never_escalates_beyond_critical():
    state = _state("critical", {
        "n_flags": 5, "n_confirmed_fraud": REPEAT_OFFENDER_MIN_CONFIRMED_FRAUD, "fp_rate": 0.2,
    })
    assert adaptive_gate(state) == "no_adjustment"


def test_repeat_offender_takes_priority_over_chronic_false_alarm():
    """If a merchant somehow qualifies for both signals, escalate wins - documented priority."""
    state = _state("high", {
        "n_flags": 5,
        "n_confirmed_fraud": REPEAT_OFFENDER_MIN_CONFIRMED_FRAUD,
        "fp_rate": 0.9,  # would also qualify for chronic-false-alarm
    })
    assert adaptive_gate(state) == "escalate"


def test_category_fallback_only_fires_for_cold_start_merchants():
    """A merchant WITH sufficient individual history should never fall through to category fallback."""
    state = _state(
        "high",
        history_record={"n_flags": CHRONIC_FALSE_ALARM_MIN_FLAGS + 5, "n_confirmed_fraud": 0, "fp_rate": 0.2},
        category_record={"n_flags": 100, "fp_rate": 0.99},
    )
    assert adaptive_gate(state) == "no_adjustment"  # not chronic (fp_rate too low), not cold-start


def test_category_fallback_fires_for_cold_start_with_elevated_category():
    state = _state(
        "high",
        history_record={"n_flags": 0, "n_confirmed_fraud": 0, "fp_rate": None},
        category_record={"n_flags": CATEGORY_FALLBACK_MIN_FLAGS, "fp_rate": CATEGORY_FALLBACK_FP_RATE},
    )
    assert adaptive_gate(state) == "category_downgrade"


def test_category_fallback_never_touches_critical():
    """Deliberately conservative: category signal is weak, so it must never fire on 'critical'."""
    state = _state(
        "critical",
        history_record={"n_flags": 0, "n_confirmed_fraud": 0, "fp_rate": None},
        category_record={"n_flags": CATEGORY_FALLBACK_MIN_FLAGS, "fp_rate": 0.99},
    )
    assert adaptive_gate(state) == "no_adjustment"


def test_category_fallback_requires_min_sample_size():
    state = _state(
        "high",
        history_record={"n_flags": 0, "n_confirmed_fraud": 0, "fp_rate": None},
        category_record={"n_flags": CATEGORY_FALLBACK_MIN_FLAGS - 1, "fp_rate": 0.99},
    )
    assert adaptive_gate(state) == "no_adjustment"


# ---- Full graph invocation (integration-level, still fast) ----

def test_full_graph_produces_valid_severity_and_action():
    app = build_adaptive_graph()
    init_state = {
        "spike": {
            "merchant_id": "M_TEST", "hour_bucket": "test-window",
            "fraud_score": 0.95, "true_label": None,
            "top_reasons": [{"feature": "count_zscore", "value": 5.0, "direction": "increased", "shap_contribution": 1.2}],
        },
        "merchant_history": {}, "category_history": {}, "merchant_category": "grocery",
        "base_severity": "", "severity": "", "action": "", "alert_draft": "",
        "audit_trail": [], "reasoning_notes": [], "_explanation_text": "",
        "_history_record": {}, "_category_record": {},
    }
    final_state = app.invoke(init_state)

    assert final_state["severity"] in ("medium", "high", "critical")
    assert final_state["action"] in ("QUEUE_FOR_BATCH_REVIEW", "ESCALATE_TO_ANALYST", "AUTO_HOLD_AND_ESCALATE")
    assert len(final_state["audit_trail"]) > 0
    assert final_state["alert_draft"] != ""


# ---- LLM alert drafting (mocked - no real API key available in this sandbox) ----

def test_draft_via_llm_returns_none_without_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    result = _draft_via_llm(
        spike={"merchant_id": "M1", "hour_bucket": "t", "fraud_score": 0.9},
        severity="high", explanation="test", reasoning_notes=[],
    )
    assert result is None


def test_draft_via_llm_parses_successful_response(monkeypatch):
    """
    Mocks the Anthropic client to verify the integration code correctly
    constructs the request and parses the response - this exercises the
    code path that can't be tested against a real API in this sandbox.
    """
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key-for-test")

    mock_text_block = MagicMock()
    mock_text_block.text = "MOCKED ALERT: Merchant M1 flagged at high severity."
    mock_response = MagicMock()
    mock_response.content = [mock_text_block]

    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_response

    with patch("anthropic.Anthropic", return_value=mock_client):
        result = _draft_via_llm(
            spike={"merchant_id": "M1", "hour_bucket": "t", "fraud_score": 0.9},
            severity="high", explanation="count_zscore=5.0", reasoning_notes=["no adjustment"],
        )

    assert result == "MOCKED ALERT: Merchant M1 flagged at high severity."
    # verify the request was actually constructed with the right model/args
    call_kwargs = mock_client.messages.create.call_args.kwargs
    assert call_kwargs["model"] == "claude-sonnet-4-6"
    assert "M1" in call_kwargs["messages"][0]["content"]


def test_draft_via_llm_falls_back_gracefully_on_api_error(monkeypatch):
    """If the API key is invalid/expired or the call fails for any reason,
    the function must return None so the caller falls back to the
    deterministic template - never raise and crash the pipeline."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key-for-test")

    mock_client = MagicMock()
    mock_client.messages.create.side_effect = Exception("simulated auth failure")

    with patch("anthropic.Anthropic", return_value=mock_client):
        result = _draft_via_llm(
            spike={"merchant_id": "M1", "hour_bucket": "t", "fraud_score": 0.9},
            severity="high", explanation="test", reasoning_notes=[],
        )

    assert result is None, "Must fall back to None (not raise) on any API error"


def test_advisory_mode_is_default_and_preserves_model_severity():
    """
    Because bootstrap evaluation showed history-based overrides harmed
    critical-tier precision on synthetic data, severity changes must be
    advisory-only by default: the suggestion is recorded in advisory_severity
    and reasoning_notes, while the model's severity and routed action stand.
    """
    from agent.adaptive_triage_agent import ROUTE_ACTIONS

    app = build_adaptive_graph()
    chronic_fp_history = {
        "M_FP": {"n_flags": 4, "n_confirmed_fraud": 0, "n_false_positive": 4, "fp_rate": 1.0}
    }
    base_input = {
        "spike": {
            "merchant_id": "M_FP",
            "hour_bucket": "2026-02-20 12:00:00",
            "fraud_score": 0.9999,
            "top_reasons": [],
        },
        "merchant_history": chronic_fp_history,
        "category_history": {},
        "merchant_category": "grocery",
        "base_severity": "",
        "severity": "",
        "action": "",
        "alert_draft": "",
        "audit_trail": [],
        "reasoning_notes": [],
        "_explanation_text": "",
        "_history_record": {},
        "_category_record": {},
    }

    # Default mode: advisory_only=True (omitted) -> model severity retained
    out_advisory = app.invoke(dict(base_input))
    assert out_advisory["base_severity"] == "critical"
    assert out_advisory["advisory_severity"] == "high"
    assert out_advisory["severity"] == "critical"
    assert out_advisory["action"] == ROUTE_ACTIONS["critical"]
    assert any("ADVISORY" in n for n in out_advisory["reasoning_notes"])

    # Opt-in override mode: advisory_only=False -> severity updated
    out_override = app.invoke({**base_input, "advisory_only": False, "audit_trail": [], "reasoning_notes": []})
    assert out_override["base_severity"] == "critical"
    assert out_override["advisory_severity"] == "high"
    assert out_override["severity"] == "high"
    assert out_override["action"] == ROUTE_ACTIONS["high"]
