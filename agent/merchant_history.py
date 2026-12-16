"""
merchant_history.py
----------------------
Builds a per-merchant TRACK RECORD from resolved alerts, which is what
lets the triage agent reason adaptively instead of applying the same
static threshold to every merchant regardless of context.

In a real deployment, this history would come from an analyst's
resolution of each escalated alert (confirmed fraud vs. false alarm)
feeding back into the system over time. Here, we build it from the
held-out test set's ground-truth labels standing in for "already
resolved outcomes" - an honest simplification, documented explicitly:
we are NOT using future information to score a CURRENT alert (each
alert's own label is never used to score itself), we're using a
merchant's PRIOR resolved alerts to contextualize a NEW one, which is
exactly the real-world data flow.
"""

import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OUT


def build_history_from_flags(flags: list[dict]) -> dict:
    """
    flags: list of {merchant_id, hour_bucket, true_label, fraud_score, ...}
    sorted or not - we group by hour_bucket in chronological order so that
    every alert at hour_bucket == t sees ONLY outcomes from STRICTLY EARLIER
    hour buckets (< t), never concurrent alerts from the same hour.
    """
    flags_sorted = sorted(flags, key=lambda f: f["hour_bucket"])

    history = defaultdict(lambda: {"n_flags": 0, "n_confirmed_fraud": 0, "n_false_positive": 0})
    per_alert_history = []

    from itertools import groupby
    for hb, bucket_iter in groupby(flags_sorted, key=lambda f: f["hour_bucket"]):
        bucket_flags = list(bucket_iter)
        # 1) Snapshot ALL alerts in hour_bucket == hb using strictly prior (< hb) history
        for flag in bucket_flags:
            mid = flag["merchant_id"]
            snapshot = dict(history[mid])
            snapshot["fp_rate"] = (
                snapshot["n_false_positive"] / snapshot["n_flags"] if snapshot["n_flags"] > 0 else None
            )
            per_alert_history.append({
                "merchant_id": mid,
                "hour_bucket": flag["hour_bucket"],
                "history_before_this_alert": snapshot,
            })
        # 2) Fold all outcomes from hour_bucket == hb into history for strictly later buckets
        for flag in bucket_flags:
            mid = flag["merchant_id"]
            history[mid]["n_flags"] += 1
            if flag.get("true_label") == 1:
                history[mid]["n_confirmed_fraud"] += 1
            elif flag.get("true_label") == 0:
                history[mid]["n_false_positive"] += 1

    final_history = {mid: dict(v) for mid, v in history.items()}
    for mid, v in final_history.items():
        v["fp_rate"] = round(v["n_false_positive"] / v["n_flags"], 3) if v["n_flags"] > 0 else None

    return final_history, per_alert_history


def build_category_history_from_flags(flags: list[dict], merchant_to_category: dict) -> tuple[dict, list]:
    """
    Same leakage-safe, time-ordered construction as build_history_from_flags,
    but keyed by business CATEGORY instead of individual merchant. Groups by
    hour_bucket so concurrent alerts in the same hour never leak into each other.
    """
    flags_sorted = sorted(flags, key=lambda f: f["hour_bucket"])

    cat_history = defaultdict(lambda: {"n_flags": 0, "n_confirmed_fraud": 0, "n_false_positive": 0})
    per_alert_cat_history = []

    from itertools import groupby
    for hb, bucket_iter in groupby(flags_sorted, key=lambda f: f["hour_bucket"]):
        bucket_flags = list(bucket_iter)
        for flag in bucket_flags:
            mid = flag["merchant_id"]
            cat = merchant_to_category.get(mid, "unknown")
            snapshot = dict(cat_history[cat])
            snapshot["fp_rate"] = (
                snapshot["n_false_positive"] / snapshot["n_flags"] if snapshot["n_flags"] > 0 else None
            )
            per_alert_cat_history.append({
                "merchant_id": mid,
                "category": cat,
                "hour_bucket": flag["hour_bucket"],
                "category_history_before_this_alert": snapshot,
            })
        for flag in bucket_flags:
            mid = flag["merchant_id"]
            cat = merchant_to_category.get(mid, "unknown")
            cat_history[cat]["n_flags"] += 1
            if flag.get("true_label") == 1:
                cat_history[cat]["n_confirmed_fraud"] += 1
            elif flag.get("true_label") == 0:
                cat_history[cat]["n_false_positive"] += 1

    final_cat_history = {cat: dict(v) for cat, v in cat_history.items()}
    for cat, v in final_cat_history.items():
        v["fp_rate"] = round(v["n_false_positive"] / v["n_flags"], 3) if v["n_flags"] > 0 else None

    return final_cat_history, per_alert_cat_history


def lookup_history(merchant_id: str, full_history: dict) -> dict:
    """Used by the live demo / new alerts: current cumulative history for a merchant."""
    return full_history.get(merchant_id, {"n_flags": 0, "n_confirmed_fraud": 0, "n_false_positive": 0, "fp_rate": None})


if __name__ == "__main__":
    import pandas as pd

    with open(f"{OUT}/flagged_spikes_explained.json") as f:
        flags = json.load(f)

    final_history, per_alert_history = build_history_from_flags(flags)

    merchants = pd.read_csv(f"{OUT}/merchants.csv")
    merchant_to_category = dict(zip(merchants.merchant_id, merchants.category))
    final_cat_history, per_alert_cat_history = build_category_history_from_flags(flags, merchant_to_category)

    with open(f"{OUT}/merchant_history.json", "w") as f:
        json.dump(final_history, f, indent=2)
    with open(f"{OUT}/per_alert_history_snapshots.json", "w") as f:
        json.dump(per_alert_history, f, indent=2)
    with open(f"{OUT}/category_history.json", "w") as f:
        json.dump(final_cat_history, f, indent=2)
    with open(f"{OUT}/per_alert_category_history_snapshots.json", "w") as f:
        json.dump(per_alert_cat_history, f, indent=2)

    repeat_merchants = {k: v for k, v in final_history.items() if v["n_flags"] >= 2}
    high_fp_merchants = {k: v for k, v in final_history.items() if v["fp_rate"] and v["fp_rate"] >= 0.66 and v["n_flags"] >= 2}
    repeat_fraud_merchants = {k: v for k, v in final_history.items() if v["n_confirmed_fraud"] >= 2}

    print(f"Total merchants with history: {len(final_history)}")
    print(f"Merchants with 2+ flags: {len(repeat_merchants)}")
    print(f"Merchants with high false-positive rate (>=66%, 2+ flags): {len(high_fp_merchants)}")
    print(f"Merchants with 2+ CONFIRMED fraud incidents: {len(repeat_fraud_merchants)}")
    print("\nExample high-FP merchant (candidate for severity downgrade):")
    if high_fp_merchants:
        k = list(high_fp_merchants.keys())[0]
        print(f"  {k}: {high_fp_merchants[k]}")
    print("\nExample repeat-fraud merchant (candidate for severity escalation):")
    if repeat_fraud_merchants:
        k = list(repeat_fraud_merchants.keys())[0]
        print(f"  {k}: {repeat_fraud_merchants[k]}")

    print("\n--- Category-level history (cold-start fallback) ---")
    for cat, v in sorted(final_cat_history.items(), key=lambda x: -x[1]["n_flags"]):
        print(f"  {cat:15s} n_flags={v['n_flags']:3d}  fp_rate={v['fp_rate']}")
