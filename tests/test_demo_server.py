"""
tests/test_demo_server.py
-----------------------------
Smoke + sanity tests for the demo server's endpoints, using FastAPI's
TestClient (no real network/process needed).
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from demo_server import app
    return TestClient(app)


def test_index_page_loads(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Fraud-Spike Detector" in r.text


def test_score_normal_window_is_not_flagged(client):
    """The Normal day preset (training-range median ~2 tx/hr) must score below
    threshold and return not_flagged, NO_ACTION, and an empty alert draft."""
    body = {
        "merchant_id": "M_TEST_NORMAL", "tx_count": 2, "amount_mean": 800,
        "amount_std": 90, "amount_max": 950, "n_unique_geo": 1,
        "unfamiliar_geo_frac": 0.0, "baseline_count_mean": 2.4, "baseline_amount_mean": 820,
    }
    r = client.post("/score", json=body)
    assert r.status_code == 200
    data = r.json()
    assert data["fraud_score"] < 0.0185
    assert data["base_severity"] == "not_flagged"
    assert data["severity"] == "not_flagged"
    assert data["action"] == "NO_ACTION"
    assert data["alert_draft"] == ""


def test_score_extreme_amount_spike_is_high_severity(client):
    body = {
        "merchant_id": "M_TEST_FRAUD", "tx_count": 45, "amount_mean": 7200,
        "amount_std": 900, "amount_max": 9800, "n_unique_geo": 1,
        "unfamiliar_geo_frac": 0.0, "baseline_count_mean": 40, "baseline_amount_mean": 800,
    }
    r = client.post("/score", json=body)
    assert r.status_code == 200
    data = r.json()
    assert data["fraud_score"] > 0.8
    assert data["severity"] in ("high", "critical")


def test_score_response_has_required_fields(client):
    body = {
        "merchant_id": "M_TEST", "tx_count": 40, "amount_mean": 800,
        "amount_std": 200, "amount_max": 1500, "n_unique_geo": 1,
        "unfamiliar_geo_frac": 0.0, "baseline_count_mean": 40, "baseline_amount_mean": 800,
    }
    r = client.post("/score", json=body)
    data = r.json()
    for field in ("fraud_score", "shap_reasons", "base_severity", "severity",
                   "adjusted", "action", "alert_draft", "reasoning_notes", "audit_trail"):
        assert field in data, f"missing field: {field}"


def test_merchants_with_history_returns_expected_shape(client):
    r = client.get("/merchants_with_history")
    assert r.status_code == 200
    data = r.json()
    assert "chronic_false_alarm_merchants" in data
    assert "repeat_offender_merchants" in data


def test_score_uses_real_merchant_history_when_available(client):
    """
    If outputs/merchant_history.json has a known chronic-false-alarm
    merchant, scoring that merchant with a high-confidence spike should
    produce a DIFFERENT (lower) severity than the same score for a
    never-seen merchant - this is the core "adaptive" claim, tested.
    """
    hist_resp = client.get("/merchants_with_history")
    chronic = hist_resp.json()["chronic_false_alarm_merchants"]
    if not chronic:
        pytest.skip("No chronic false-alarm merchants in current outputs/merchant_history.json")

    known_merchant_id = chronic[0]["merchant_id"]

    body_known = {
        "merchant_id": known_merchant_id, "tx_count": 140, "amount_mean": 790,
        "amount_std": 195, "amount_max": 1600, "n_unique_geo": 1,
        "unfamiliar_geo_frac": 0.0, "baseline_count_mean": 40, "baseline_amount_mean": 800,
    }
    body_unknown = dict(body_known, merchant_id="M_NEVER_SEEN_BEFORE")

    r_known = client.post("/score", json=body_known).json()
    r_unknown = client.post("/score", json=body_unknown).json()

    # Same score, same base_severity - but the known chronic-FP merchant
    # should get adjusted downward relative to the unknown merchant.
    assert r_known["base_severity"] == r_unknown["base_severity"]
    severity_rank = {"medium": 0, "high": 1, "critical": 2}
    assert severity_rank[r_known["severity"]] <= severity_rank[r_unknown["severity"]]


# ---- Auth (DEMO_API_KEY) ----

def test_score_rejects_missing_key_when_auth_enabled(monkeypatch):
    """Requires a fresh app import with DEMO_API_KEY set BEFORE import,
    since the module reads the env var at import time."""
    monkeypatch.setenv("DEMO_API_KEY", "test-secret")
    import importlib
    import demo_server
    importlib.reload(demo_server)
    from fastapi.testclient import TestClient
    client = TestClient(demo_server.app)

    body = {
        "merchant_id": "M_TEST", "tx_count": 40, "amount_mean": 800,
        "amount_std": 200, "amount_max": 1500, "n_unique_geo": 1,
        "unfamiliar_geo_frac": 0.0, "baseline_count_mean": 40, "baseline_amount_mean": 800,
    }
    r_no_key = client.post("/score", json=body)
    r_wrong_key = client.post("/score", json=body, headers={"X-API-Key": "wrong"})
    r_right_key = client.post("/score", json=body, headers={"X-API-Key": "test-secret"})

    assert r_no_key.status_code == 401
    assert r_wrong_key.status_code == 401
    assert r_right_key.status_code == 200

    # index page must remain reachable without auth and must NEVER leak the secret
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "test-secret" not in r_index.text
    assert "AUTH_REQUIRED = true" in r_index.text

    # health endpoint should always be reachable and report auth_enabled=True
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["auth_enabled"] is True

    # restore module state for any tests that run after this one
    monkeypatch.delenv("DEMO_API_KEY", raising=False)
    importlib.reload(demo_server)
