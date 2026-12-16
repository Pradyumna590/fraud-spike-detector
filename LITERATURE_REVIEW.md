# Literature Review — Fraud-Spike Detector + Adaptive Triage Agent

## 1. Scope and purpose

This review positions the project's design choices — cost-sensitive
thresholding, gradient-boosted tree detection benchmarked against
unsupervised and rule-based baselines, SHAP-based explainability, a
synthetic benchmark methodology, and an agentic triage layer with
conditional history-based reasoning — against published research. The
goal is not to claim novelty where none exists (most of this project's
individual techniques are established practice), but to (a) show the
design choices are grounded in the literature rather than arbitrary,
and (b) identify honestly where this project's specific contribution
sits relative to what has already been published.

## 2. Cost-sensitive learning in fraud detection

The theoretical basis for optimizing a classification threshold against
an explicit cost matrix rather than accuracy or F1 traces to Elkan's
foundational 2001 IJCAI paper, which formalized when a cost matrix is
economically coherent and showed how the optimal decision threshold
relates to the ratio of misclassification costs rather than a fixed 0.5
cutoff (Elkan, 2001). This is the direct theoretical justification for
this project's central methodological choice: sweeping thresholds to
minimize total expected cost rather than optimizing F1 or accuracy.

This approach is well established specifically within fraud detection.
A comparative study on network intrusion detection using XGBoost found
that a default 0.5 threshold was substantially suboptimal under a 10:1
false-negative-to-false-positive cost ratio, with the true cost-optimal
threshold sitting near 0.08 — a finding structurally identical to this
project's own result, where the cost-optimal threshold sits near 0.05
under an assumed ~166:1 cost ratio (₹2,500 missed-fraud cost vs. ₹15
review cost). A recent paper on cost-aware sequential decision-making
across triage domains (medical, fraud, hiring) uses cost figures for
fraud that are strikingly close to this project's own assumptions — a
roughly 50-fold asymmetry between the cost of a false positive (account
friction) and a false negative (missed fraud), in the same order of
magnitude as this project's chosen ratio. This convergence, arrived at
independently, is reassuring: the assumed cost structure in this
project is not an arbitrary invention but sits within the range other
researchers have independently assumed reasonable for similar problems.

Multiple recent studies on credit card and financial fraud confirm the
broader pattern this project's cost-sensitivity analysis surfaces:
models optimized purely for accuracy systematically under-weight false
negatives, and cost-sensitive thresholding closes that gap, though the
"right" cost ratio is itself a business assumption requiring
justification — which is exactly the gap this project's cost-sensitivity
sweep (Section 6, "cost_sensitivity.py") was built to address:
demonstrating that the recommended threshold is stable across a wide
range of plausible cost-ratio assumptions, not just the one chosen.

## 3. Tree-based supervised models vs. unsupervised baselines

XGBoost (Chen & Guestrin, 2016) is the dominant gradient-boosting
implementation across the fraud-detection literature surveyed here,
appearing as the primary or comparison model in nearly every recent
paper found. Isolation Forest (Liu, Ting & Zhou, 2008) is similarly
the standard unsupervised anomaly-detection baseline, valued
specifically for requiring no fraud labels at all — relevant to fraud
detection because confirmed fraud labels are often scarce, delayed, or
unavailable early in a deployment's life.

The relationship this project found between these two approaches — an
unsupervised baseline (Isolation Forest) recovering strong recall but
very weak precision, with XGBoost achieving a substantially better
precision/recall balance — replicates a documented pattern rather than
being an unusual result. A 2026 comparative study under extreme class
imbalance found that unsupervised anomaly-detection techniques (Isolation
Forest, One-Class SVM, an autoencoder) achieved good recall but low
precision relative to a supervised XGBoost baseline, with XGBoost
achieving the best F1 score of the compared methods. A separate 2026
study comparing Isolation Forest directly against a supervised Random
Forest under preserved (unaltered) class imbalance similarly found the
supervised model substantially ahead on precision, recall, and F1. This
project's own baseline comparison — Isolation Forest reaching 0.023
precision and 0.859 recall against XGBoost's 0.406 precision and 0.935
recall — sits squarely within this documented pattern.

Less standard, and worth flagging honestly, is this project's inclusion
of a *zero-ML heuristic rule* (flag if count or amount exceeds 3x the
merchant's own baseline, or geography is unfamiliar) as an additional
baseline. This is not a technique drawn from a specific cited paper —
it is closer to the "rule-based" comparison point implicitly assumed in
much of the applied fraud-detection literature but rarely reported as
an explicit, evaluated baseline. The finding that this simple heuristic
reached 91.6% of the cost savings XGBoost achieved is the kind of result
that is easy to omit from a paper (since it complicates a clean "ML
wins" narrative) but is exactly the honest comparison a practitioner
would want before justifying the added complexity of a trained model.

## 4. Explainability via SHAP in financial fraud detection

SHAP (Lundberg & Lee, 2017) is the dominant post-hoc explainability
method across the financial fraud and credit-risk literature reviewed
here, consistently motivated by the same regulatory and trust argument
this project's design assumes: tree-ensemble models like XGBoost achieve
strong predictive performance but are opaque, and financial institutions
face both a practical need (analyst trust in an escalated alert) and, in
many jurisdictions, a regulatory expectation of explainability before an
automated decision can affect a customer or merchant. Multiple recent
papers pair XGBoost or ensemble methods with SHAP explicitly for this
reason, and one study built specifically on the PaySim dataset (see
Section 5) used SHAP analysis to provide attribute-level interpretability
for regulatory and stakeholder trust purposes, mirroring the design
rationale behind this project's `top_shap_reasons` function feeding
directly into the triage agent's alert draft.

One documented methodological pitfall is worth noting because this
project's pipeline was checked against it: applying oversampling (e.g.,
SMOTE) before computing SHAP background distributions can distort
explanation fidelity, sometimes called the "explainability-imbalance
paradox" in recent work. This project does not use synthetic
oversampling (SMOTE) at all — class imbalance is instead handled via
XGBoost's native `scale_pos_weight`, computed only from the training
split — which avoids this specific failure mode, though this was a
design choice made independently rather than in direct response to
that literature.

## 5. Synthetic benchmark datasets in fraud-detection research

PaySim (Lopez-Rojas, Elmir & Axelsson, 2016) is the most widely used
public synthetic dataset for mobile-money fraud research, explicitly
created because real transaction data is rarely shareable due to
privacy and competitive sensitivity — a limitation acknowledged
throughout the literature, not unique to this project. PaySim itself is
generated by an agent-based simulation calibrated against aggregated
statistics from a real mobile-money operator, not real transaction-level
data. This matters for how this project's own honesty framing should be
read: even the most widely cited "real-world" benchmark in this space is
itself synthetic, generated from aggregate statistics rather than
individual real transactions. This project's approach — generating
synthetic data deliberately designed with hard negatives (benign
demand-surge patterns indistinguishable from fraud on volume alone) —
is a stricter, not looser, standard than simply using PaySim's default
generation, though it has not been benchmarked against PaySim directly
(see the project README's "External validation on a public dataset"
section for the concrete, disclosed limitation here: the PaySim adapter
was built and unit-tested but never run against the actual 6.3-million-row
dataset, since Kaggle and Maven Central were both unreachable from the
development sandbox).

## 6. Agentic and LLM-orchestrated fraud triage

The specific architectural pattern this project's `adaptive_triage_agent.py`
follows — a graph-based agent with conditional branching, an audit
trail, and bounded (non-open-ended) actions over financial decisions —
maps closely onto an actively emerging industry and open-source pattern
built on LangGraph specifically for fraud and security-alert triage.
Independent projects and technical write-ups describe near-identical
graph shapes: classify or score an alert, investigate or explain it,
and route to one of a small number of pre-approved actions, with
human-in-the-loop escalation reserved for high-risk decisions. One
described industry pattern explicitly separates a rule-based/ML risk
score from an LLM-based decision layer that checks historical alert
outcomes before finalizing a severity — conceptually the same two-tier
structure (merchant history first, category-level fallback second)
implemented in this project's `adaptive_gate` function, though arrived
at independently.

This project's explicit constraint that the agent never has open-ended
authority over money — every severity level maps to exactly one of
three pre-approved actions, and even the highest severity only
triggers an auto-hold-and-escalate rather than an autonomous fund
transfer or account closure — reflects a design principle increasingly
emphasized in recent work on agentic-system risk: bounded, auditable
action spaces rather than autonomous LLM decision-making over
high-stakes financial outcomes. Recent research specifically examining
collaborative LLM-agent systems documents the real risk of
under-constrained multi-agent financial systems being exploited or
behaving unpredictably at scale — directly supporting the design
decision to keep this project's action space small, fixed, and rule-
gated rather than delegating the routing decision itself to an LLM.

## 7. Where this project's contribution actually sits

Being precise about this matters more than overselling it. Almost every
individual technique used here — cost-sensitive thresholding, XGBoost
vs. Isolation Forest baselines, SHAP explainability, a LangGraph-based
triage agent with bounded actions — is established, well-published
practice, and this project does not claim to introduce a new
algorithm. The specific combination and the evaluation discipline
applied are where any genuine contribution lies:

- **Deliberately engineered hard negatives** (`benign_flash_sale`
  events with fraud-like count spikes but normal amount/geo) that force
  the model to be evaluated on discriminating fraud from legitimate
  demand surges, not just detecting "any spike." This is a stricter
  self-imposed evaluation standard than simply using an existing
  benchmark's default label distribution.
- **A cost-sensitivity robustness sweep** (varying the assumed
  false-negative cost across a 40x range and showing the recommended
  threshold barely moves) as a direct, quantified answer to the
  standard "how do you know your cost assumption is right?" critique
  of cost-sensitive learning — a critique the literature raises but
  which individual applied papers do not always address quantitatively.
- **Two-tier, leakage-safe adaptive reasoning** (a merchant's own
  track record first, a category-level cross-merchant fallback second
  for cold-start merchants) implemented with explicit, tested
  leakage-safety guarantees (an alert's own outcome never appears in
  its own "history before this alert" snapshot) — and an honest,
  quantified report of where this mechanism helps (68% downgrade
  precision) versus where it barely moves the needle on this
  particular synthetic benchmark (2.8% cold-start coverage from the
  category fallback), rather than reporting only the favorable half.

## 8. Published results in context (not directly comparable)

The table below places this project's headline numbers alongside
figures reported in the literature reviewed above. These are **not
directly comparable** — different datasets, different fraud
prevalence, different cost assumptions, and in most cited cases, real
or PaySim-derived data rather than this project's own hard-negative
synthetic benchmark. The table is included to show the project's
numbers are in a plausible, non-anomalous range for this problem class,
not to claim it outperforms or matches any specific published result.

| Source | Dataset | Model | Precision | Recall | Notes |
|---|---|---|---|---|---|
| This project | Own synthetic (hard-negative) | XGBoost | 0.406 | 0.935 | Cost-optimal threshold, not F1-optimal |
| Comparative anomaly-detection study (2026) | Real card-fraud, 0.17% fraud rate | XGBoost | — | — | Best F1 = 0.64; unsupervised baselines had good recall, low precision |
| Isolation Forest vs. Random Forest study (2026) | Real financial data, preserved imbalance | Random Forest | — | — | RF substantially outperformed Isolation Forest on all metrics |
| PaySim + SHAP ensemble study (2025) | PaySim (6.36M records) | Voting ensemble | — | — | 99.9% accuracy reported; accuracy is a weak metric under this dataset's ~0.13% fraud rate, so not directly comparable to precision/recall reported here |
| Cost-sensitive XGBoost, network intrusion (2026) | Network intrusion data, 10:1 cost ratio | XGBoost | — | — | Cost-optimal threshold ≈0.08 vs. default 0.5 — same qualitative finding as this project |

## 9. References

- Elkan, C. (2001). The Foundations of Cost-Sensitive Learning.
  *Proceedings of the 17th International Joint Conference on Artificial
  Intelligence (IJCAI)*, 973–978.
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting
  System. *Proceedings of the 22nd ACM SIGKDD International Conference
  on Knowledge Discovery and Data Mining*, 785–794.
- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest.
  *Proceedings of the 2008 Eighth IEEE International Conference on Data
  Mining (ICDM)*, 413–422.
- Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to
  Interpreting Model Predictions. *Advances in Neural Information
  Processing Systems (NeurIPS) 30*, 4765–4774.
- Lopez-Rojas, E. A., Elmir, A., & Axelsson, S. (2016). PaySim: A
  Financial Mobile Money Simulator for Fraud Detection. *Proceedings of
  the 28th European Modeling and Simulation Symposium (EMSS)*, Larnaca,
  Cyprus.
- Cost-Sensitive Threshold Optimization for Network Intrusion Detection:
  A Per-Class Approach with XGBoost. (2026). *Electronics*, 15(7), 1542.
  https://doi.org/10.3390/electronics15071542
- Bayesian Orchestration of Multi-LLM Agents for Cost-Aware Sequential
  Decision-Making. (2026). arXiv:2601.01522.
- Credit Card Fraud Detection: A Comparative Study of Anomaly Detection
  and Supervised Learning under Extreme Class Imbalance. (2026).
  ResearchGate preprint.
- Comparative Analysis of Supervised and Unsupervised Machine Learning
  Techniques for Fraud Detection in Imbalanced Financial Datasets.
  (2026). SSRN.
- An Explainable AI Framework for Fraud Detection in Financial
  Ecosystems: Balancing Accuracy, Interpretability, and Compliance.
  (2025). ResearchGate preprint. (PaySim + SHAP ensemble study.)
- Shapley Value-Guided Adaptive Ensemble Learning for Explainable
  Financial Fraud Detection with U.S. Regulatory Compliance Validation.
  (2026). arXiv:2604.14231. (Source of the "explainability-imbalance
  paradox" discussion in Section 4.)
- When AI Agents Collude Online: Financial Fraud Risks by Collaborative
  LLM Agents on Social Platforms. (2025/2026). arXiv:2511.06448.
- Dissecting an Enterprise-Grade LangGraph Multi-Agent System for
  High-Velocity Fraud Detection. (2026). c-sharpcorner.com technical
  article.
- A Multi Agent Approach to Fraud Detection with LangGraph. (2025).
  Medium technical article, illustrating the rule + ML + LLM layered
  decision pattern referenced in Section 6.

## 10. Honest limitations of this review

This is a review of literature discovered via targeted web search while
building the project, not a systematic literature review conducted with
a defined search protocol, inclusion/exclusion criteria, or coverage of
older foundational work beyond the specific papers needed to ground each
design choice (e.g., this review does not cover SMOTE, cost curves,
ROC-convex-hull methods, or the broader imbalanced-learning literature
in depth, despite these being adjacent and relevant). Several cited
sources are preprints or non-peer-reviewed technical write-ups (Medium
articles, SSRN/ResearchGate preprints, industry blog posts) rather than
peer-reviewed venues, which is appropriate for grounding an applied
engineering project's design choices but would need tightening — more
peer-reviewed sources, a defined search methodology, broader coverage —
before this document could stand as a formal academic literature review
chapter.
