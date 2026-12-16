# Fraud-Spike Detector + Adaptive LangGraph Triage Agent

[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-38%20passing-brightgreen.svg)](tests/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Live%20Demo-009688.svg)](demo_server.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Summary

An end-to-end merchant fraud-spike detection and bounded-action triage system built with **XGBoost**, **TreeSHAP**, **LangGraph**, and **FastAPI**. It aggregates transaction streams into hourly per-merchant windows, computes strictly causal rolling baselines (`shift(1)` prior to aggregation), selects a cost-optimal operating threshold over **every unique validation score** on a chronological validation split, explains every alert with exact TreeSHAP values, and routes flagged spikes through a history-aware LangGraph triage agent to bounded operational actions.

> **Dataset note:** The primary dataset (`541,258` transactions across `150` merchants) is **synthetic** (`data/generate_data.py`), designed with **benign flash-sale hard negatives** (legitimate demand surges with high velocity but normal amounts and geographies).
>
> **Bottom-line findings (stated plainly):**
> 1. **Cheapest method & threshold-grid fix:** Using one shared, exact threshold search across **every unique validation score** (replacing an earlier `0.05`-floor grid that unfairly handicapped base-rate-calibrated LightGBM and low-threshold XGBoost), **XGBoost is the cheapest method** on the original test set (`INR 13,255` vs. `INR 18,465` for the 3x rule, `INR 23,555` for Logistic Regression, and `INR 29,980` for LightGBM) and across 10 fresh seeds `2001–2010` (`INR 5,678 ± 1,650`, statistically beating Logistic Regression by `INR 6,814` and LightGBM by `INR 5,320`, while beating the 3x rule's `INR 6,418 ± 3,214` non-significantly). Under the earlier `0.05`-floor grid (`seeds 1001–1010`), Logistic Regression had beaten XGBoost on cost (`INR 7,181` vs. `INR 11,721`) and the 3x rule had beaten XGBoost on the original test set (`INR 18,465` vs. `INR 24,600`) — both reversals were artifacts of the `0.05` floor. In the review-cost sweep (`INR 15–300`), XGBoost is cheapest at `INR 15–50` and `INR 150–300`, while the 3x rule is cheapest at `INR 75–100`.
> 2. **Adaptive triage agent:** The history-aware agent showed **no statistically significant improvement** in high+critical precision or tiered routing cost on this synthetic benchmark, and **significantly degraded critical-tier precision** (`-0.1613`, 95% CI `[-0.3056, -0.0357]`; `24` harmful changes including `10` true frauds wrongly downgraded). It is included as a bounded, auditable orchestration pattern, not as a claimed accuracy or cost win.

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

> **Why the threshold grid changed:** Previously, `pick_threshold_by_cost` used a fixed `0.05–0.95` grid. That `0.05` floor artificially penalized unweighted LightGBM (whose base-rate-calibrated optimal threshold is `0.00002`, cutting its cost from `INR 70,990` to `INR 29,980`) and XGBoost (whose validation-optimal threshold is `0.0185`, cutting its cost from `INR 24,600` to `INR 13,255`), while leaving Logistic Regression (`t* = 0.834`) unaffected. Replacing the fixed grid with an exact vectorized sweep over every unique validation score treats all models identically.

### 3. 10-Seed Comparison with Paired 95% CIs (New `2001–2010` vs. Old `1001–1010`)

**New fair unique-validation-score grid (`outputs/multi_seed_comparison.json`, fresh seeds `2001–2010`, mean ± std):**

| Method | Total Cost (INR) | Precision | Recall | PR-AUC | Cost Diff vs. XGBoost [95% CI] |
|---|---:|---:|---:|---:|---|
| 3x heuristic rule | 6,418 ± 3,214 | 0.298 ± 0.061 | 0.959 ± 0.041 | — | +740 [-1,354, +3,382] |
| Logistic Regression | 12,492 ± 5,944 | 0.355 ± 0.119 | 0.901 ± 0.072 | 0.612 ± 0.087 | +6,814 [+3,571, +10,447] |
| LightGBM (unweighted) | 10,998 ± 4,119 | 0.266 ± 0.103 | 0.924 ± 0.032 | 0.783 ± 0.093 | +5,320 [+3,339, +7,397] |
| **XGBoost** | **5,678 ± 1,650** | 0.343 ± 0.142 | **0.968 ± 0.015** | **0.825 ± 0.064** | — |

- On `2001–2010`, **XGBoost** statistically beats Logistic Regression on cost (`-INR 6,814`), recall (`+0.068`), and PR-AUC (`+0.213` `[+0.169, +0.258]`), and statistically beats LightGBM on cost (`-INR 5,320`) and recall (`+0.044`). Against the 3x rule at INR 15 review cost, XGBoost's mean advantages in cost (`-INR 740` `[-3,382, +1,354]`) and precision (`+0.045` `[-0.038, +0.126]`) are not statistically significant.

**Earlier `0.05`-floor grid (`outputs/multi_seed_comparison_1001_1010.json`, seeds `1001–1010`, archived for transparency):**

| Method | Total Cost (INR) | Precision | Recall | PR-AUC | Cost Diff vs. XGBoost [95% CI] |
|---|---:|---:|---:|---:|---|
| 3x heuristic rule | 10,455 ± 8,043 | 0.313 ± 0.046 | 0.936 ± 0.059 | — | -1,266 [-6,537, +4,802] |
| **Logistic Regression** | **7,181 ± 3,697** | 0.299 ± 0.108 | **0.967 ± 0.023** | 0.648 ± 0.097 | **-4,540 [-8,286, -563]** |
| LightGBM (unweighted) | 27,155 ± 11,452 | 0.669 ± 0.122 | 0.788 ± 0.082 | 0.814 ± 0.073 | +15,434 [+10,019, +21,592] |
| XGBoost | 11,721 ± 6,310 | 0.568 ± 0.076 | 0.916 ± 0.047 | **0.857 ± 0.051** | — |

### 4. Review-Cost Sweep: Where Each Method Is Cheapest (`outputs/review_cost_sweep.json`)

Sweeping review cost from **INR 15 to INR 300** (FN cost fixed at INR 2,500; thresholds re-selected on Validation over all unique scores at every step):
- **INR 15–50:** **XGBoost** is cheapest (`INR 13,255` at INR 15; `INR 20,850` at INR 50 vs. `INR 26,550` for 3x rule).
- **INR 75–100:** **3x heuristic rule** is cheapest (`INR 32,325–38,100` vs. `INR 35,275–38,700` for XGBoost).
- **INR 150–300:** **XGBoost** is decisively cheapest (`INR 45,550` vs. `49,650` at INR 150; **`INR 67,300` vs. `84,300` at INR 300** — saving **INR 17,000 / 20.2%** vs. the 3x rule and **INR 22,000** vs. Logistic Regression).

### 5. Ablation, Cross-Validation, & Out-of-Distribution Stress Tests

- **Feature ablation (`outputs/ablation_study.csv`):** Removing any group increases cost (`geo`: +38.5%, `velocity`: +59.7%, `baseline_relative`: +71.3%, `amount`: +161.8%); `RAW-ONLY` increases cost by **+280.9%** (`PR-AUC 0.823 → 0.135`).
- **5-fold expanding-window CV (`outputs/cross_validation_summary.json`):** `PR-AUC 0.821 ± 0.030`, `ROC-AUC 0.994 ± 0.010`, `Recall 0.880 ± 0.046`, `Precision 0.480 ± 0.114`.
- **Stress tests without retraining (`outputs/robustness_test.csv`, evaluated at `t = 0.200`):**

| Stress Scenario | PR-AUC | Precision | Recall | Total Cost (INR) |
|---|---:|---:|---:|---:|
| `baseline_clean` (seed=101) | 0.885 | 0.519 | 0.958 | 9,465 |
| `subtler_spikes` (weaker amplitudes) | **0.665** (-0.220) | 0.533 | **0.727** (-0.231) | **46,350** |
| `more_benign_flash_sales` (4x hard negatives) | **0.535** (-0.350) | **0.196** (-0.323) | 0.914 | 16,550 |
| `label_noise` (10% FN missed, 0.1% FP flipped) | **0.601** (-0.284) | 0.583 | **0.681** (-0.277) | **58,760** |
| `shifted_fraud_patterns` (geo-heavy + hybrid) | 0.857 | **0.367** (-0.152) | 0.923 | 8,970 |

---

## Architecture Diagram

```mermaid
flowchart LR
    A[Raw Transactions] --> B[Hourly Merchant Windows\nCausal Rolling Baselines]
    B --> C[XGBoost Classifier\nChronological Train/Val/Test]
    C --> D[Val-Derived Threshold t*\n& Severity Bands P50 / P90]
    C --> E[Exact TreeSHAP\nPer-Alert Top Drivers]
    D --> F[Adaptive LangGraph Agent]
    E --> F
    H[(Strictly Prior Merchant\n& Category History)] --> F
    F --> G{Conditional Gate}
    G -->|Repeat Offender| I[Escalate Severity]
    G -->|Chronic False Alarm| J[Downgrade Severity]
    G -->|Cold-Start Category FP| K[Conservative Downgrade]
    G -->|Neutral / Thin History| L[Keep Base Severity]
    I & J & K & L --> M[Draft Alert\nClaude API or Template]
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
pip install -r requirements.txt
pytest -v

python main.py                  # Full 6-stage pipeline + outputs/cost_baselines.json
python make_charts.py           # SHAP summary + cost-vs-threshold charts
python agent_evaluation.py      # Model-only vs. adaptive agent + 95% bootstrap CIs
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

We compare **(a) model-only severity** (`medium >= 0.0185`, `high >= 0.4062`, `critical >= 0.9994`) against **(b) model + history-aware LangGraph agent** on all `217` flagged test alerts (`74` true fraud, `143` false positives) using strictly prior (`hour_bucket < t`) resolution history.

**Ground-truth definition of "correct" vs. "harmful":**
- **Downgrade (`severity < base_severity`):** Correct if `true_label == 0`; harmful if `true_label == 1` (true fraud wrongly downgraded).
- **Escalation (`severity > base_severity`):** Correct if `true_label == 1`; harmful if `true_label == 0` (false positive wrongly escalated).

| Metric | Model-Only | Model + Adaptive Agent | Difference (Agent − Model) | 95% Bootstrap CI (2,000 resamples) |
|---|---:|---:|---:|---:|
| High + Critical Alerts | 121 | 102 | -19 | — |
| High + Critical Precision | 0.5620 | 0.5882 | +0.0263 | [-0.0323, +0.0893] |
| Critical Alerts | 16 | 31 | +15 | — |
| **Critical Precision** | **1.0000** | **0.8387** | **-0.1613** | **[-0.3056, -0.0357]** |
| Binary Detection Cost (INR) | 13,255 | 13,255 | 0 | — |
| Tiered Routing Cost (INR) | 21,315 | 24,680 | +3,365 | [-751.5, +7,726.1] |

- **Changes (`56 / 217` alerts changed, `161` unchanged):** `32` correct (`57.1%`: 20 downgrades, 12 escalations) vs. **`24` harmful (`42.9%`: `10` true frauds wrongly downgraded, `14` false positives wrongly escalated)**.
- **Conclusion:** High+critical precision and routing-cost CIs straddle zero, while **critical-tier precision dropped significantly** (`[-0.3056, -0.0357]`; under the earlier `t=0.200` run, it was `[-0.3158, 0.0000]`). Because synthetic spikes are injected i.i.d. across merchants rather than concentrating in persistent repeat offenders, prior merchant history does not improve triage on this dataset.

---

## Future Work: PaySim External Benchmark

External validation on [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) (Lopez-Rojas et al., 2016 — a **simulated public mobile-money benchmark**, not real-world transaction logs) is listed as **future work** and is not reported as a result here. Because PaySim fraud occurs in transaction-level `TRANSFER` and `CASH_OUT` flows rather than merchant-hour spikes, future PaySim benchmarking should use a transaction-level formulation with chronological splitting, excluding `isFlaggedFraud` and post-transaction label-leaking balance columns.

---

## Limitations

1. **Synthetic primary dataset:** All reported numbers are on synthetic merchant transaction streams; production deployment requires retraining and calibrating on real labeled chargeback/fraud data.
2. **Threshold sensitivity & baseline closeness at low review cost:** At INR 15 review cost vs. INR 2,500 FN cost, XGBoost's cost difference vs. the 3x rule across 10 seeds (`-INR 740`, 95% CI `[-3,382, +1,354]`) is not statistically significant, and the 3x rule is cheapest at INR 75–100 review cost.
3. **No improvement from the adaptive agent:** The history-aware agent produced 24 harmful adjustments (including 10 true frauds wrongly downgraded) and significantly lowered critical-tier precision (`[-0.3056, -0.0357]`) on i.i.d. synthetic data.
4. **Degradation under distribution shift:** Without retraining, XGBoost recall dropped from `0.958` to `0.727` on subtler spikes and `0.681` under label noise, and precision fell to `0.196` under 4x benign flash sales.
5. **Simulated actions:** `AUTO_HOLD_AND_ESCALATE` logs an auditable routing action rather than calling a live settlement API.

---

*Originally built for the Razorpay AI Buildathon (Track 02: AI Risk Manager), then expanded with leak-free Train/Val/Test evaluation, exact unique-score threshold selection, 10-seed paired benchmarks, review-cost sensitivity, out-of-distribution stress testing, and CI verification.*
