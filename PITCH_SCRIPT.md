# Pitch Script — Fraud-Spike Detector + Triage Agent
**Track 02: AI Risk Manager | Target: 5 minutes**

---

## [0:00–0:40] The problem (hook + framing)

> "Every fraud detection system faces the same tension: catch more fraud,
> and you annoy more legitimate merchants with false alarms. Miss fraud,
> and it costs real money. Most hackathon fraud detectors show you an
> accuracy number and stop there. We're going to show you something
> different: not just a model, but a system that KNOWS how confident it
> should be, and proves it."

**[Show architecture diagram: data → features → XGBoost → SHAP → LangGraph agent → routed action]**

> "Here's the pipeline. A merchant's transaction stream comes in, we
> compute rolling features relative to THAT merchant's own history, an
> XGBoost model scores each hourly window, SHAP explains WHY it was
> flagged, and a LangGraph agent turns that into a bounded, auditable
> action — never an open-ended decision over money."

---

## [0:40–1:30] The hardest part: making the evaluation honest

> "Here's the thing we think most teams will skip: our first version of
> this had 100% recall and near-perfect AUC. That's not a win — that's a
> red flag. It meant our synthetic fraud spikes were too easy to spot."

**[Show: before/after — recall 1.0 → recall 0.93]**

> "So we deliberately injected 'benign flash sales' into the data —
> legitimate demand surges that LOOK like fraud spikes in volume, but
> aren't. Once the model had to tell those apart from real fraud, our
> precision dropped to 0.41. That's not a worse result — it's an HONEST
> one. A model that can't be fooled by a legitimate sale is worth more
> than one that flags everything."

---

## [1:30–2:30] Proving the model choice, not asserting it

**[Show: baseline_comparison.png]**

> "We didn't just pick XGBoost and hope. We ran the same benchmark
> through Isolation Forest — unsupervised, no labels at all — and
> LightGBM. XGBoost cut the expected cost by 92% versus doing nothing;
> the other two only got to 63% and 76%. That's a real comparison, not a
> single number in isolation."

**[Show: ablation_study.png]**

> "We also asked: which features actually matter? We removed each
> feature group one at a time and measured the cost impact. Every group
> hurts to lose — amount-related features the most, at nearly 3x the
> cost if removed. And skipping feature engineering entirely — just raw
> counts and amounts — makes the model almost 5x more expensive to run.
> Our feature engineering isn't decoration. It's load-bearing."

---

## [2:30–3:30] The result that should actually convince you

**[Show: cost_sensitivity.png — this is the strongest visual, save it for the peak]**

> "Every cost-based fraud model has a dirty secret: it depends on someone
> guessing the right rupee cost of a missed fraud. We assumed ₹2,500.
> What if we're wrong? What if it's actually ₹250, or ₹10,000?"

> "We swept that assumption across a 40x range. The recommended
> threshold barely moves — from 0.02 to 0.06 — and recall stays between
> 93.5% and 94.6% the ENTIRE time. Our recommendation doesn't depend on
> getting a business assumption exactly right. That's the difference
> between a demo and something you could actually deploy."

**[Optional, if time: show cross_validation.png]**

> "We also validated this isn't a lucky train/test split — five
> time-based folds, recall stays between 82% and 95% throughout."

---

## [3:30–4:15] The agent layer — what happens after detection

**[Show: an example alert_draft + audit_trail from triaged_alerts.json]**

> "Detection alone isn't useful to a risk analyst. Our LangGraph agent
> takes every flagged window, pulls the SHAP explanation, assesses
> severity, and routes it to one of three bounded actions — auto-hold,
> escalate, or batch review. Every step is logged to an audit trail. No
> open-ended authority over money — every action is pre-approved and
> explainable after the fact."

**[If time allows — this is your best differentiator if you have it]**

> "We went one step further. The same fraud score doesn't always mean
> the same thing for every merchant. So we gave the agent real
> conditional branching based on each merchant's own track record — not
> an LLM improvising, a deterministic, auditable rule: if a merchant has
> repeatedly triggered false alarms before, we hold them back from an
> immediate auto-hold. If they have prior confirmed fraud, they get less
> benefit of the doubt at the same score."

**[Show: live demo — pick the "chronic false-alarm" merchant preset, run a velocity spike]**

> "Watch this: same score, 0.97 — for a new merchant this auto-holds
> their funds. For this merchant, who's had 3 prior flags that all
> turned out to be false alarms, the agent holds back to 'escalate to
> analyst' instead. That's adaptive reasoning, not a static threshold."

> "And we're honest about where this works and where it doesn't: our
> downgrade rule is right 68% of the time. Our escalation rule is only
> right a third of the time — but that's because it only fires on cases
> the model was already unsure about. We flagged that as a known
> limitation rather than hiding it."

---

## [4:15–4:45] What's next / limitations (shows maturity, not weakness)

> "This is built on synthetic data, and we're upfront about that — but
> the SAME evaluation methodology is designed to run on real PaySim data
> too, which we've built an adapter for. What we're really pitching isn't
> just a model — it's an evaluation discipline: don't trust a number
> until you've tried to break it with a harder benchmark, a baseline
> comparison, an ablation, and a sensitivity sweep."

---

## [4:45–5:00] Close

> "Cost-optimal, not accuracy-optimal. Proven against baselines, not
> assumed. Robust to being wrong about the business assumptions. That's
> what we built in the time we had — thank you."

---

## Anticipated Q&A (rehearse these — judges will ask at least 2 of these)

**Q: "Why is precision only 0.41? Isn't that bad?"**
> "Because we optimized for cost, not F1. A missed fraud costs 166x more
> than an unnecessary review in our assumed cost structure, so the
> optimal threshold deliberately accepts more false positives. We showed
> this holds even if that cost ratio assumption is off by 40x."

**Q: "This is synthetic data — how do you know it generalizes?"**
> "Two things: first, we built in hard negatives specifically so the
> model can't just learn 'any spike = fraud' — it has to use amount and
> geo signal, not just volume. Second, we built an adapter for PaySim, a
> public academic benchmark, so the same methodology can be validated
> externally." *(Say this confidently only if you've actually run PaySim
> before the pitch — if not, say "designed to be validated" instead of
> implying it's done.)*

**Q: "Why not just use an LLM for the whole thing?"**
> "Because money-affecting decisions need to be bounded and auditable,
> not open-ended. Our agent's routing logic is deterministic and
   rule-based on purpose — the LLM's job (if we add one) would be
   explaining a decision in natural language, never making it."

**Q: "What would you do with more time?"**
> "Validate on real PaySim results, add cross-merchant graph features to
> catch coordinated fraud rings, and give the agent memory of a
> merchant's past flags so repeated benign spikes get demoted faster."

## Delivery notes
- Practice the [2:30–3:30] section until it's smooth — it's your best
  differentiator and should NOT sound read off a script.
- If judges cut you off early, protect the cost-sensitivity result above
  everything else — it's the single hardest-to-argue-with finding you have.
- Have `outputs/triaged_alerts.json` open in a second tab in case someone
  asks to see a real example, not just the summary chart.
