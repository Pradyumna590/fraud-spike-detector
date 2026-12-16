"""
generate_data.py
-----------------
Synthetic transaction data generator for the Fraud-Spike Detector.

Simulates per-merchant transaction activity over time and injects three
classes of "fraud spike" anomalies:
    1. VELOCITY spike  - sudden burst in transaction COUNT (e.g. bot/script abuse)
    2. AMOUNT spike    - sudden burst in average transaction VALUE (e.g. card testing -> big-ticket fraud)
    3. GEO spike       - sudden surge in transactions from unfamiliar geographies

Design notes (kept close to how a real merchant's transaction log looks):
    - Each merchant has its own baseline behaviour (mean daily count, mean
      amount, typical geography mix) so a "spike" is defined RELATIVE to
      that merchant's own history, not a global threshold.
    - Spikes are injected as short bursts (a few hours) inside otherwise
      normal days, which is what makes this a genuinely hard detection
      problem (as opposed to obviously-different fraud days).
    - We keep ~1-3% of merchant-days containing an injected spike, which
      is a realistic label imbalance for this kind of problem.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

RNG_SEED = 42


def _merchant_profiles(n_merchants: int, rng: np.random.Generator) -> pd.DataFrame:
    """Create a baseline behavioural profile for each merchant."""
    categories = ["grocery", "electronics", "fashion", "travel", "food_delivery",
                  "subscription", "utilities", "pharmacy"]
    geo_pool = ["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai", "Pune",
                "Kolkata", "Ahmedabad", "Jaipur", "Lucknow"]

    profiles = []
    for mid in range(n_merchants):
        category = rng.choice(categories)
        # Larger merchants transact more often and in higher amounts
        scale = rng.lognormal(mean=0.0, sigma=0.9)
        base_daily_count = max(5, int(rng.normal(40, 15) * scale))
        base_amount_mean = max(50, rng.normal(800, 400) * scale)
        base_amount_std = base_amount_mean * rng.uniform(0.2, 0.5)

        # Each merchant typically operates out of 1-3 "home" geographies
        n_home_geo = rng.integers(1, 4)
        home_geo = list(rng.choice(geo_pool, size=n_home_geo, replace=False))

        profiles.append({
            "merchant_id": f"M{mid:04d}",
            "category": category,
            "base_daily_count": base_daily_count,
            "base_amount_mean": round(base_amount_mean, 2),
            "base_amount_std": round(base_amount_std, 2),
            "home_geo": home_geo,
        })
    return pd.DataFrame(profiles)


def generate_transactions(
    n_merchants: int = 150,
    n_days: int = 60,
    spike_rate: float = 0.02,
    seed: int = RNG_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate a synthetic transaction-level dataset.

    Returns
    -------
    transactions : pd.DataFrame
        One row per transaction: merchant_id, timestamp, amount, geo,
        is_fraud_spike (ground truth label, transaction inherits its
        window's label - used ONLY for evaluation, never as a feature).
    spike_windows : pd.DataFrame
        One row per injected spike window (ground truth metadata), useful
        for reporting recovered/detected spikes later.
    """
    rng = np.random.default_rng(seed)
    all_geo = ["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai", "Pune",
               "Kolkata", "Ahmedabad", "Jaipur", "Lucknow", "Unknown-VPN-Exit"]

    merchants = _merchant_profiles(n_merchants, rng)
    start_date = datetime(2026, 1, 1)

    tx_rows = []
    spike_rows = []
    spike_id_counter = 0

    for _, m in merchants.iterrows():
        for day in range(n_days):
            day_date = start_date + timedelta(days=day)
            n_tx_today = max(1, int(rng.poisson(m.base_daily_count)))

            inject_spike = rng.random() < spike_rate
            # Hard negatives: BENIGN spikes that look superficially similar to
            # fraud (velocity/amount jumps) but are legitimate business events
            # (flash sale, payday demand surge, viral product). These are
            # NEVER labeled fraud. Without these, a naive "any spike = fraud"
            # rule would look artificially perfect - including them forces
            # the model to actually use amount/geo shape, not just volume.
            inject_benign_spike = (not inject_spike) and (rng.random() < spike_rate * 1.5)
            spike_type = None
            spike_hour_start = None
            spike_hour_end = None

            if inject_spike:
                spike_type = rng.choice(["velocity", "amount", "geo"], p=[0.45, 0.35, 0.20])
                spike_hour_start = rng.integers(0, 20)
                spike_hour_end = min(24, spike_hour_start + rng.integers(1, 4))
                spike_id_counter += 1
                spike_rows.append({
                    "spike_id": f"S{spike_id_counter:05d}",
                    "merchant_id": m.merchant_id,
                    "date": day_date.date(),
                    "spike_type": spike_type,
                    "hour_start": spike_hour_start,
                    "hour_end": spike_hour_end,
                })

            # Normal transactions for the day
            hours = rng.integers(0, 24, size=n_tx_today)
            for h in hours:
                in_spike_window = (
                    inject_spike and spike_hour_start <= h < spike_hour_end
                )
                amount = rng.normal(m.base_amount_mean, m.base_amount_std)
                geo = rng.choice(m.home_geo)
                label = 0

                if in_spike_window:
                    label = 1

                tx_rows.append({
                    "merchant_id": m.merchant_id,
                    "category": m.category,
                    "timestamp": day_date + timedelta(hours=int(h), minutes=int(rng.integers(0, 60))),
                    "amount": round(max(10, amount), 2),
                    "geo": geo,
                    "is_fraud_spike": label,
                    "spike_type": spike_type if in_spike_window else "none",
                })

            # Extra injected transactions during the spike window itself
            if inject_spike:
                if spike_type == "velocity":
                    extra_n = rng.integers(30, 90)
                    for _ in range(extra_n):
                        h = rng.integers(spike_hour_start, spike_hour_end)
                        amount = rng.normal(m.base_amount_mean, m.base_amount_std * 0.5)
                        tx_rows.append({
                            "merchant_id": m.merchant_id,
                            "category": m.category,
                            "timestamp": day_date + timedelta(hours=int(h), minutes=int(rng.integers(0, 60))),
                            "amount": round(max(10, amount), 2),
                            "geo": rng.choice(m.home_geo),
                            "is_fraud_spike": 1,
                            "spike_type": "velocity",
                        })

                elif spike_type == "amount":
                    extra_n = rng.integers(5, 15)
                    multiplier = rng.uniform(6, 15)
                    for _ in range(extra_n):
                        h = rng.integers(spike_hour_start, spike_hour_end)
                        amount = m.base_amount_mean * multiplier * rng.uniform(0.8, 1.2)
                        tx_rows.append({
                            "merchant_id": m.merchant_id,
                            "category": m.category,
                            "timestamp": day_date + timedelta(hours=int(h), minutes=int(rng.integers(0, 60))),
                            "amount": round(amount, 2),
                            "geo": rng.choice(m.home_geo),
                            "is_fraud_spike": 1,
                            "spike_type": "amount",
                        })

                elif spike_type == "geo":
                    extra_n = rng.integers(10, 30)
                    foreign_geo = [g for g in all_geo if g not in m.home_geo]
                    for _ in range(extra_n):
                        h = rng.integers(spike_hour_start, spike_hour_end)
                        amount = rng.normal(m.base_amount_mean, m.base_amount_std)
                        tx_rows.append({
                            "merchant_id": m.merchant_id,
                            "category": m.category,
                            "timestamp": day_date + timedelta(hours=int(h), minutes=int(rng.integers(0, 60))),
                            "amount": round(max(10, amount), 2),
                            "geo": rng.choice(foreign_geo),
                            "is_fraud_spike": 1,
                            "spike_type": "geo",
                        })

            elif inject_benign_spike:
                # A legitimate demand surge: higher COUNT (like a fraud
                # velocity spike) but amounts and geography stay squarely
                # within the merchant's normal baseline - this is the
                # discriminating signal the model has to learn.
                bh_start = rng.integers(0, 20)
                bh_end = min(24, bh_start + rng.integers(1, 4))
                extra_n = rng.integers(20, 60)  # milder than a fraud velocity spike (30-90)
                for _ in range(extra_n):
                    h = rng.integers(bh_start, bh_end)
                    amount = rng.normal(m.base_amount_mean, m.base_amount_std)  # NORMAL amount dist
                    tx_rows.append({
                        "merchant_id": m.merchant_id,
                        "category": m.category,
                        "timestamp": day_date + timedelta(hours=int(h), minutes=int(rng.integers(0, 60))),
                        "amount": round(max(10, amount), 2),
                        "geo": rng.choice(m.home_geo),  # stays in home geo
                        "is_fraud_spike": 0,
                        "spike_type": "benign_flash_sale",
                    })

    transactions = pd.DataFrame(tx_rows).sort_values(["merchant_id", "timestamp"]).reset_index(drop=True)
    spike_windows = pd.DataFrame(spike_rows)

    return transactions, spike_windows, merchants


if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import OUT

    os.makedirs(OUT, exist_ok=True)
    tx, spikes, merchants = generate_transactions()
    tx.to_csv(f"{OUT}/transactions.csv", index=False)
    spikes.to_csv(f"{OUT}/spike_windows.csv", index=False)
    merchants.to_csv(f"{OUT}/merchants.csv", index=False)

    print(f"Generated {len(tx):,} transactions across {tx.merchant_id.nunique()} merchants")
    print(f"Injected {len(spikes)} fraud-spike windows")
    print(f"Positive rate (transaction level): {tx.is_fraud_spike.mean():.4%}")
    print(tx.spike_type.value_counts())
