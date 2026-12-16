"""
tests/test_merchant_history.py
----------------------------------
Tests the leakage-safety of merchant and category history construction -
the foundation the adaptive agent's whole "track record" story rests on.
If an alert's own outcome leaked into its own "history before this
alert" snapshot, the adaptive precision numbers reported elsewhere would
be meaningless.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.merchant_history import build_history_from_flags, build_category_history_from_flags, lookup_history


def _toy_flags():
    """
    Four flags for the same merchant, in chronological order:
    1st: benign (true_label=0)
    2nd: benign (true_label=0)
    3rd: fraud  (true_label=1)
    4th: fraud  (true_label=1)
    """
    return [
        {"merchant_id": "M1", "hour_bucket": "2026-01-01 01:00:00", "true_label": 0},
        {"merchant_id": "M1", "hour_bucket": "2026-01-01 02:00:00", "true_label": 0},
        {"merchant_id": "M1", "hour_bucket": "2026-01-01 03:00:00", "true_label": 1},
        {"merchant_id": "M1", "hour_bucket": "2026-01-01 04:00:00", "true_label": 1},
    ]


def test_first_alert_has_zero_prior_history():
    flags = _toy_flags()
    _, per_alert = build_history_from_flags(flags)

    first_snapshot = per_alert[0]["history_before_this_alert"]
    assert first_snapshot["n_flags"] == 0, "The very first alert for a merchant must have no prior history"


def test_history_snapshot_excludes_current_alert_own_outcome():
    """
    The alert that IS the 3rd fraud incident must not see itself counted
    in its own 'prior confirmed fraud' number - only the outcomes of
    alerts 1 and 2 (both benign) should be visible to it.
    """
    flags = _toy_flags()
    _, per_alert = build_history_from_flags(flags)

    third_snapshot = per_alert[2]["history_before_this_alert"]
    assert third_snapshot["n_flags"] == 2, "3rd alert should see exactly 2 prior alerts"
    assert third_snapshot["n_confirmed_fraud"] == 0, (
        "3rd alert's own fraud outcome must NOT be counted in its own prior history"
    )
    assert third_snapshot["n_false_positive"] == 2


def test_history_accumulates_correctly_in_order():
    flags = _toy_flags()
    _, per_alert = build_history_from_flags(flags)

    fourth_snapshot = per_alert[3]["history_before_this_alert"]
    assert fourth_snapshot["n_flags"] == 3
    assert fourth_snapshot["n_confirmed_fraud"] == 1  # only the 3rd alert's fraud outcome
    assert fourth_snapshot["n_false_positive"] == 2


def test_final_cumulative_history_totals_all_alerts():
    flags = _toy_flags()
    final_history, _ = build_history_from_flags(flags)

    assert final_history["M1"]["n_flags"] == 4
    assert final_history["M1"]["n_confirmed_fraud"] == 2
    assert final_history["M1"]["n_false_positive"] == 2
    assert final_history["M1"]["fp_rate"] == 0.5


def test_lookup_history_returns_neutral_for_unknown_merchant():
    record = lookup_history("M_NEVER_SEEN", {"M1": {"n_flags": 5}})
    assert record["n_flags"] == 0
    assert record["fp_rate"] is None


def test_category_history_pools_across_merchants_and_stays_leakage_safe():
    """Two different merchants in the same category - category history
    should pool their outcomes, and still respect chronological order."""
    flags = [
        {"merchant_id": "MA", "hour_bucket": "2026-01-01 01:00:00", "true_label": 0},
        {"merchant_id": "MB", "hour_bucket": "2026-01-01 02:00:00", "true_label": 0},
        {"merchant_id": "MA", "hour_bucket": "2026-01-01 03:00:00", "true_label": 1},
    ]
    merchant_to_category = {"MA": "grocery", "MB": "grocery"}
    final_cat, per_alert_cat = build_category_history_from_flags(flags, merchant_to_category)

    # The 3rd alert (MA's 2nd) should see BOTH prior alerts (MA's 1st AND
    # MB's 1st) in its category history, since category pools merchants.
    third_snapshot = per_alert_cat[2]["category_history_before_this_alert"]
    assert third_snapshot["n_flags"] == 2
    assert third_snapshot["n_false_positive"] == 2

    assert final_cat["grocery"]["n_flags"] == 3
    assert final_cat["grocery"]["n_confirmed_fraud"] == 1


def test_same_hour_alerts_do_not_leak_into_each_other():
    """Two alerts in the exact same hour_bucket must NOT see each other's outcomes."""
    flags = [
        {"merchant_id": "M1", "hour_bucket": "2026-02-20 14:00:00", "true_label": 1, "fraud_score": 0.9},
        {"merchant_id": "M2", "hour_bucket": "2026-02-20 14:00:00", "true_label": 0, "fraud_score": 0.7},
        {"merchant_id": "M3", "hour_bucket": "2026-02-20 15:00:00", "true_label": 0, "fraud_score": 0.6},
    ]
    m2c = {"M1": "electronics", "M2": "electronics", "M3": "electronics"}
    _, per_alert = build_category_history_from_flags(flags, m2c)

    assert per_alert[0]["category_history_before_this_alert"]["n_flags"] == 0
    assert per_alert[1]["category_history_before_this_alert"]["n_flags"] == 0
    assert per_alert[2]["category_history_before_this_alert"]["n_flags"] == 2
