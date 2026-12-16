# Fraud-Spike Detector + Adaptive LangGraph Triage Agent

[![CI](https://github.com/Pradyumna590/fraud-spike-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/Pradyumna590/fraud-spike-detector/actions/workflows/ci.yml)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Live%20Demo-009688.svg)](demo_server.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Summary

An end-to-end merchant fraud-spike detection and bounded-action triage system built with **XGBoost**, **TreeSHAP**, **LangGraph**, and **FastAPI**. It aggregates transaction streams into hourly per-merchant windows, computes strictly causal rolling baselines (`shift(1)` prior to aggregation), selects a cost-optimal operating threshold over **every unique validation score** on a chronological validation split, explains every alert with exact TreeSHAP values, and routes flagged spikes through an auditable LangGraph triage agent.

> **Dataset note:** The primary dataset (`541,258` transactions across `150` merchants) is **synthetic** (`data/generate_data.py`), designed with **benign flash-sale hard negatives** (legitimate demand surges with high velocity but normal amounts and geographies).
>
> **Bottom-line findings (stated plainly):**
> 1. **Cheapest method & 20-seed pooled benchmark:** Using one shared exact threshold search over **every unique validation score** across **20 pooled synthetic seeds (`1001–1010` + `2001–2010`)**, **XGBoost is the cheapest method overall** (`INR 7,323 ± 3,364`, `PR-AUC 0.841 ± 0.059`, `Recall 0.955 ± 0.034`), clearly beating LightGBM (`INR 12,531`, diff `-INR 5,208`, 95% CI `[-8,134, -2,194]`). Against **Logistic Regression** (`INR 10,265`), the cost win is **borderline** (XGBoost was cheaper on **14 of 20 seeds**; diff `-INR 2,943`, 95% CI `[-5,706, -130]` barely excludes zero, and LR had slightly lower mean cost on the `1001–1010` subset alone). Against the **3x heuristic rule** (`INR 8,436 ± 6,311`), XGBoost is statistically tied on cost at INR 15 review cost (`-INR 1,114`, 95% CI `[-4,140, +1,567]`), while adding risk ranking, an adjustable threshold, and per-alert SHAP explanations.
> 2. **Adaptive triage agent (now advisory-only by default):** Counterfactual bootstrap evaluation showed that applying the agent's history-based severity overrides **did measurable harm** on this synthetic benchmark (`24` harmful changes, **`10` true frauds wrongly downgraded**, and a **statistically significant `-0.1613` drop in critical-tier precision**, 95% CI `[-0.3056, -0.0357]`). Consequently, severity overrides are **advisory-only by default**: the agent surfaces its suggestion and reasoning notes, while retaining the model's severity and routed action.

---

## Key Results

All single-split test metrics below are evaluated on the strictly untouched final 20% chronological test split (`30,690` merchant-hour windows, `78` positive fraud windows) using thresholds selected strictly on the earlier 15% validation split over **every unique validation score**. Default cost assumptions: **INR 15** per review (FP or TP), **INR 2,500** per missed fraud spike (FN).

### 1. Operating-Point & Cost-Baseline Comparison (`outputs/cost_baselines.json`)

The **93.2% cost reduction** is measured specifically against the **no-detection baseline** (`INR 195,000` → `INR 13,255`):

| Strategy | Threshold | Precision | Recall | TP / FP / FN | Total Cost (INR) | XGBoost Savings vs. Baseline |
|---|---:|---:|---:|---|---:|---:|
| No detection (predict all 0) | — | 0.000 | 0.000 | 0 / 0 / 78 | 195,000 | +93.2% |
| Flag everything (predict all 1) | — | 0.003 | 1.000 | 78 / 30,612 / 0 | 460,350 | +97.1% |
| 3x heuristic rule (no ML) | binary rule | 0.312 | 0.923 | 72 / 159 / 6 | 18,465 | +28.2% |
| XGBoost (default 0.50 cutoff) | 0.500 | 0.595 | 0.846 | 66 / 45 / 12 | 31,665 | +58.1% |
| **XGBoost (val-optimal cutoff)** | **0.0185** | **0.341** | **0.949** | **74 / 143 / 4** | **13,255** | — |

### 2. Model Comparison on Original Split (`outputs/baseline_comparison.csv`)

| Model | Val Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC | Total Cost (INR) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Simple heuristic rule (no ML) | binary | 0.312 | 0.923 | 0.466 | — | — | 18,465 |
| Isolation Forest (unsupervised) | 0.427627 | 0.028 | 0.731 | 0.054 | 0.946 | 0.034 | 83,235 |
| Logistic Regression (supervised) | 0.834356 | 0.295 | 0.897 | 0.444 | 0.983 | 0.584 | 23,555 |
| LightGBM (unweighted + val ES) | 0.000020 | 0.205 | 0.872 | 0.332 | 0.978 | 0.766 | 29,980 |
| **XGBoost (main pipeline)** | **0.018473** | **0.341** | **0.949** | **0.502** | **0.998** | **0.823** | **13,255** |

> **Why the threshold grid changed:** Previously, `pick_threshold_by_cost` used a fixed `0.05–0.95` grid, which unfairly penalized base-rate-calibrated LightGBM (`t* = 0.00002`, cutting cost from `INR 70,990` to `INR 29,980`) and XGBoost (`t* = 0.0185`, cutting cost from `INR 24,600` to `INR 13,255`). Replacing the fixed grid with an exact vectorized sweep over every unique validation score treats all models identically.

### 3. Multi-Seed Benchmarks with Paired 95% CIs (Exact Unique-Val-Score Thresholding)

**Pooled 20-Seed Benchmark (`outputs/multi_seed_comparison_20seeds.json`, seeds `1001–1010` + `2001–2010`, mean ± std):**

| Method | Total Cost (INR) | Precision | Recall | PR-AUC | Cost Diff vs. XGBoost [95% CI] |
|---|---:|---:|---:|---:|---|
| 3x heuristic rule | 8,436 ± 6,311 | 0.306 ± 0.053 | 0.948 ± 0.051 | — | +1,114 [-1,567, +4,140] |
| Logistic Regression | 10,265 ± 5,138 | 0.337 ± 0.120 | 0.928 ± 0.060 | 0.630 ± 0.092 | +2,943 [+130, +5,706] |
| LightGBM (unweighted) | 12,531 ± 7,979 | 0.291 ± 0.142 | 0.921 ± 0.059 | 0.799 ± 0.083 | +5,208 [+2,194, +8,134] |
| **XGBoost** | **7,323 ± 3,364** | **0.382 ± 0.171** | **0.955 ± 0.034** | **0.841 ± 0.059** | — |

**Breakdown by 10-seed block (identical exact unique-validation-score method):**
- **Seeds `2001–2010` (`outputs/multi_seed_comparison.json`):** XGBoost `INR 5,678 ± 1,650` (`PR-AUC 0.825 ± 0.064`, `Recall 0.968 ± 0.015`, `Precision 0.343 ± 0.142`) vs. 3x rule `INR 6,418 ± 3,214` (`+740 [-1,354, +3,382]`), LightGBM `INR 10,998 ± 4,119` (`PR-AUC 0.783`, `+5,320 [+3,339, +7,397]`), Logistic Regression `INR 12,492 ± 5,944` (`PR-AUC 0.612`, `+6,814 [+3,571, +10,447]`).
- **Seeds `1001–1010` (`outputs/multi_seed_comparison_1001_1010_exact.json`):** Logistic Regression `INR 8,039 ± 3,064` (`PR-AUC 0.648`, `-929 [-4,055, +1,845]` vs. XGBoost — not statistically significant), XGBoost `INR 8,967 ± 3,893` (`PR-AUC 0.857 ± 0.051`, `Recall 0.942 ± 0.043`, `Precision 0.420 ± 0.196`), 3x rule `INR 10,455 ± 8,043` (`+1,488 [-3,416, +6,948]`), LightGBM `INR 14,064 ± 10,593` (`PR-AUC 0.814`, `+5,097 [-622, +10,856]`). *(Under the earlier `0.05`-floor grid archived in `outputs/multi_seed_comparison_1001_1010.json`, LR had beaten XGBoost by `-INR 4,540` because the `0.05` floor handicapped XGBoost and LightGBM.)*

### 4. Review-Cost Sweep: Where Each Method Is Cheapest (`outputs/review_cost_sweep.json`)

Sweeping review cost from **INR 15 to INR 300** (FN cost fixed at INR 2,500; thresholds re-selected on Validation over all unique scores at every step):
- **INR 15–50:** **XGBoost** is cheapest (`INR 13,255` at INR 15; `INR 20,850` at INR 50 vs. `INR 26,550` for 3x rule).
- **INR 75–100:** **3x heuristic rule** is cheapest (`INR 32,325–38,100` vs. `INR 35,275–38,700` for XGBoost).
- **INR 150–300:** **XGBoost** is cheapest (`INR 45,550` vs. `49,650` at INR 150; `INR 67,300` vs. `84,300` at INR 300).

### 5. Ablation, Cross-Validation, Cost Sensitivity, & Out-of-Distribution Stress Tests

- **Feature ablation (`outputs/ablation_study.csv`):** Removing any group increases cost (`velocity`: +63.3%, `geo`: +143.8%, `baseline_relative`: +211.6%, `amount`: +385.0%); `RAW-ONLY` increases cost by **+601.5%** (`INR 13,255 → INR 92,980`, `PR-AUC 0.823 → 0.135`).
- **5-fold expanding-window CV (`outputs/cross_validation_summary.json`):** `PR-AUC 0.821 ± 0.030`, `ROC-AUC 0.994 ± 0.010`, `Recall 0.928 ± 0.069`, `Precision 0.243 ± 0.092`, `Cost INR 9,257 ± 4,337`.
- **FN cost-assumption sensitivity (`outputs/cost_sensitivity.csv`, FN cost INR 250–10,000):** Optimal threshold moves between `0.0185` and `0.2238`; recall stays between `0.872` and `0.949`.
- **Stress tests without retraining (`outputs/robustness_test.csv`, existing XGBoost at `t* = 0.0185`):**

| Stress Scenario | PR-AUC | Precision | Recall | Total Cost (INR) |
|---|---:|---:|---:|---:|
| `baseline_clean` (seed=101) | 0.885 | 0.359 | 0.986 | 5,425 |
| `subtler_spikes` (weaker amplitudes) | **0.665** (-0.220) | 0.399 | **0.833** (-0.153) | **29,570** |
| `more_benign_flash_sales` (4x hard negatives) | **0.535** (-0.350) | **0.138** (-0.221) | 0.948 | 13,470 |
| `label_noise` (10% FN missed, 0.1% FP flipped) | **0.601** (-0.284) | 0.345 | **0.681** (-0.305) | **59,630** |
| `shifted_fraud_patterns` (geo-heavy + hybrid) | 0.857 | **0.227** (-0.132) | 1.000 | 2,580 |

---

## Architecture Diagram

```mermaid
flowchart LR
    A[Raw Transactions] --> B[Hourly Merchant Windows\nCausal Rolling Baselines]
    B --> C[XGBoost Classifier\nChronological Train/Val/Test]
    C --> D[Val-Derived Threshold t*\n& Severity Bands P50 / P90]
    C --> E[Exact TreeSHAP\nPer-Alert Top Drivers]
    D --> F[Adaptive LangGraph Agent\nAdvisory-Only by Default]
    E --> F
    H[(Strictly Prior Merchant\n& Category History)] --> F
    F --> G{Conditional Gate}
    G -->|Repeat Offender / Chronic FP / Cold-Start| I[Log Advisory Suggestion\nRetain Model Severity]
    G -->|Neutral / Thin History| L[Keep Base Severity]
    I & L --> M[Draft Alert\nClaude API or Template]
    M --> N[Bounded Action + Audit Trail\nAUTO_HOLD / ESCALATE / BATCH]
```

---

## Charts

| Global SHAP Feature Importance | Review-Cost Sweep (INR 15–300) |
|---|---|
| ![SHAP Summary](outputs/shap_summary.png) | ![Review Cost Sweep](outputs/review_cost_sweep.png) |

| Baseline Model Comparison | Feature Ablation Study |
|---|---|
| ![Baseline Comparison](outputs/baseline_comparison.png) | ![Feature Ablation](outputs/ablation_study.png) |

| Expanding-Window Time-Series CV | Out-of-Distribution Stress Tests |
|---|---|
| ![Cross Validation](outputs/cross_validation.png) | ![Robustness Stress Test](outputs/robustness_test.png) |

---

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt          # or exact pinned versions: pip install -r requirements-lock.txt
pytest -v

python main.py                  # Full 6-stage pipeline + outputs/cost_baselines.json
python make_charts.py           # SHAP summary + cost-vs-threshold charts
python agent_evaluation.py      # Counterfactual model-only vs. agent + 95% bootstrap CIs
python baseline_comparison.py   # Single-split baselines (Heuristic, IF, LR, LGBM, XGB)
python multi_seed_comparison.py # 10-seed benchmark with paired 95% CIs
python review_cost_sweep.py     # Review cost INR 15-300 sweep & crossover plot
python robustness_test.py       # Out-of-distribution stress tests (no retraining)
```

Launch the live FastAPI demo (`http://localhost:8000`, health probe at `/health`):
```bash
python demo_server.py
```
Optional environment variables (see `.env.example`): `DEMO_API_KEY` (protects `/score` and `/merchants*` with `X-API-Key`) and `ANTHROPIC_API_KEY` (enables Claude alert narratives; deterministic template fallback otherwise).

Or via Docker:
```bash
docker build -t fraud-spike-demo .
docker run -p 8000:8000 -e DEMO_API_KEY=your-secret-key fraud-spike-demo
```

---

## Agent Evaluation (`agent_evaluation.py`, `outputs/agent_evaluation.json`)

We evaluated the counterfactual impact of applying the agent's history-based severity overrides against **(a) model-only severity** (`medium >= 0.0185`, `high >= 0.4062`, `critical >= 0.9994`) on all `217` flagged test alerts (`74` true fraud, `143` false positives) using strictly prior (`hour_bucket < t`) resolution history.

**Ground-truth definition of "correct" vs. "harmful":**
- **Downgrade (`advisory_severity < base_severity`):** Correct if `true_label == 0`; harmful if `true_label == 1` (true fraud wrongly downgraded).
- **Escalation (`advisory_severity > base_severity`):** Correct if `true_label == 1`; harmful if `true_label == 0` (false positive wrongly escalated).

| Metric | Model-Only | If Agent Overrides Applied | Difference (Agent − Model) | 95% Bootstrap CI (2,000 resamples) |
|---|---:|---:|---:|---:|
| High + Critical Alerts | 121 | 102 | -19 | — |
| High + Critical Precision | 0.5620 | 0.5882 | +0.0263 | [-0.0323, +0.0893] |
| Critical Alerts | 16 | 31 | +15 | — |
| **Critical Precision** | **1.0000** | **0.8387** | **-0.1613** | **[-0.3056, -0.0357]** |
| Binary Detection Cost (INR) | 13,255 | 13,255 | 0 | — |
| Tiered Routing Cost (INR) | 21,315 | 24,680 | +3,365 | [-751.5, +7,726.1] |

- **Changes (`56 / 217` alerts):** `32` correct (`57.1%`: 20 downgrades, 12 escalations) vs. **`24` harmful (`42.9%`: `10` true frauds wrongly downgraded, `14` false positives wrongly escalated)**.
- **Action taken:** Because overrides caused a **statistically significant drop in critical-tier precision (`-0.1613`, 95% CI `[-0.3056, -0.0357]`)** and downgraded 10 true frauds on i.i.d. synthetic data, **agent severity changes are advisory-only by default (`advisory_only=True`)**: the agent displays its `advisory_severity` and `reasoning_notes` for analyst context while keeping the model's `severity` and routed `action` intact (verified in `tests/test_adaptive_agent.py`).

---

## Future Work: PaySim External Benchmark

External validation on [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) (Lopez-Rojas et al., 2016 — a **simulated public mobile-money benchmark**, not real-world transaction logs) is listed as **future work** and is not reported as a result here. Because PaySim fraud occurs in transaction-level `TRANSFER` and `CASH_OUT` flows rather than merchant-hour spikes, future PaySim benchmarking should use a transaction-level formulation with chronological splitting, excluding `isFlaggedFraud` and post-transaction label-leaking balance columns.

---

## Limitations

1. **Synthetic primary dataset:** All reported numbers are on synthetic merchant transaction streams; production deployment requires retraining and calibrating on real labeled chargeback/fraud data.
2. **Statistical tie with 3x rule at low review cost:** Across 20 pooled seeds at INR 15 review cost, XGBoost (`INR 7,323`) and the 3x rule (`INR 8,436`) are statistically tied (`-INR 1,114`, 95% CI `[-4,140, +1,567]`), and the 3x rule is cheaper at INR 75–100 review cost.
3. **Harmful agent overrides on i.i.d. data:** Applying history-based overrides lowered critical-tier precision by `16.1 pp` and wrongly downgraded 10 true frauds; overrides are therefore advisory-only by default.
4. **Degradation under distribution shift:** Without retraining, XGBoost recall dropped from `0.986` to `0.833` on subtler spikes and `0.681` under label noise, and precision fell to `0.138` under 4x benign flash sales.
5. **Simulated actions:** `AUTO_HOLD_AND_ESCALATE` logs an auditable routing action rather than calling a live settlement API.

---

*Author: CH U V R S Pradyumna ([Pradyumna590](https://github.com/Pradyumna590)). Originally built for the Razorpay AI Buildathon (Track 02: AI Risk Manager), then expanded with leak-free Train/Val/Test evaluation, exact unique-score threshold selection, 20-seed paired benchmarks, review-cost sensitivity, out-of-distribution stress testing, advisory-only agent safeguards, and CI verification.*
