"""
config.py
---------
Shared project paths and canonical feature column definitions so every
script and module resolves outputs/ relative to the repository root
(no hardcoded OS/environment paths) and shares a single source of truth for
feature names.
"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT_DIR / "outputs"
OUT = str(OUTPUTS_DIR)

FEATURE_COLS = [
    "tx_count",
    "amount_sum",
    "amount_mean",
    "amount_std",
    "amount_max",
    "n_unique_geo",
    "unfamiliar_geo_frac",
    "merchant_baseline_count_mean",
    "merchant_baseline_amount_mean",
    "count_zscore",
    "amount_zscore",
    "count_pct_change",
    "amount_pct_change",
    "count_3h_slope",
]
