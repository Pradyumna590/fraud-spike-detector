"""
derive_severity_bands.py
---------------------------
Previously, the agent's severity bands (medium/high/critical) were three
hand-picked constants (0.30 / 0.60 / 0.85) that had no connection to the
cost-optimal binary threshold computed in model/train_model.py - two
separate, disconnected pieces of threshold logic in the same pipeline.

This derives the severity bands FROM the same cost-optimal threshold and
the empirical distribution of scores among items that already cleared
it, so there's exactly one source of truth for "what score means what":

    t*      = the cost-optimal binary threshold (below this: not even
              flagged - computed in train_model.py)
    medium  = [t*, P50 of flagged scores)   - bottom half of flagged alerts
    high    = [P50, P90 of flagged scores)  - next 40%
    critical = [P90, 1.0]                   - top 10% most confident flags

This means AUTO_HOLD_AND_ESCALATE (the most disruptive action) is
reserved for the top decile of confidence among everything that already
cleared the cost-optimal bar - not an arbitrary 0.85 that happened to
sound reasonable.
"""

import json
import os
import sys

import pandas as pd
import xgboost as xgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OUT, FEATURE_COLS
from model.train_model import time_based_train_val_test_split, pick_threshold_by_cost


def derive_bands(feats: pd.DataFrame, model: xgb.XGBClassifier) -> dict:
    """
    Derive the cost-optimal threshold t* and empirical severity bands (P50, P90)
    strictly on the VALIDATION split so the final test set remains completely untouched.
    """
    feats = feats.copy()
    feats.attrs["feature_cols"] = FEATURE_COLS
    _, val_df, _, _, _ = time_based_train_val_test_split(feats)

    proba_val = model.predict_proba(val_df[FEATURE_COLS])[:, 1]
    _, best_row = pick_threshold_by_cost(val_df["is_fraud_spike"], proba_val)
    t_star = float(best_row["threshold"])

    flagged = proba_val[proba_val >= t_star]
    if len(flagged) < 10:
        # Not enough flagged items to derive stable percentiles - fall back
        # to reasonable defaults rather than overfitting to a tiny sample.
        p50, p90 = 0.5, 0.85
    else:
        p50 = float(pd.Series(flagged).quantile(0.5))
        p90 = float(pd.Series(flagged).quantile(0.9))

    bands = {
        "t_star_binary_threshold": round(t_star, 4),
        "medium_floor": round(t_star, 4),
        "high_floor": round(p50, 4),
        "critical_floor": round(p90, 4),
        "n_flagged_used_to_derive": int(len(flagged)),
        "note": "medium=[t_star,P50), high=[P50,P90), critical=[P90,1.0] derived strictly on validation split",
    }
    return bands


if __name__ == "__main__":
    feats = pd.read_csv(f"{OUT}/features.csv", parse_dates=["hour_bucket"])
    model = xgb.XGBClassifier()
    model.load_model(f"{OUT}/xgb_model.json")

    bands = derive_bands(feats, model)
    with open(f"{OUT}/severity_bands.json", "w") as f:
        json.dump(bands, f, indent=2)

    print("Derived severity bands (single source of truth, tied to the cost-optimal threshold):")
    print(json.dumps(bands, indent=2))
