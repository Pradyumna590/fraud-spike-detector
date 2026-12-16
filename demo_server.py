"""
demo_server.py
----------------
Minimal FastAPI wrapper so the fraud-spike detector is interactive in a
live demo, not just numbers in a terminal. This is a lightweight demo
server (optional X-API-Key auth, no rate limiting) whose job is to let a
reviewer enter a scenario and watch the full pipeline run live.

Run:
    python3 demo_server.py
Then open http://localhost:8000 in a browser.

What happens on each request:
    1. A synthetic "current window" is built from the user's inputs
       (tx_count, avg amount, unique geos, etc.) relative to a merchant's
       stored historical baseline
    2. The trained XGBoost model scores it
    3. SHAP explains the top drivers
    4. The LangGraph triage agent assesses severity and drafts an alert
    5. Everything is returned as JSON and rendered in the browser
"""

import json
import os
import sys
import secrets

import pandas as pd
import xgboost as xgb
import shap
from fastapi import FastAPI, Header, HTTPException, Depends
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import OUT, FEATURE_COLS
from model.train_model import top_shap_reasons, compute_shap_values
from agent.adaptive_triage_agent import build_adaptive_graph

# ---------------------------------------------------------------------------
# Lightweight auth for the live demo. Off by default (no DEMO_API_KEY set)
# so the local workflow (`python3 demo_server.py`, open
# localhost:8000) is unchanged - if you deploy this somewhere reachable
# beyond your own laptop (ngrok, Render, shared network), set DEMO_API_KEY
# and every request must include it as a header.
# This is intentionally simple (a single shared secret, not a full auth
# system) - proportionate to "don't leave a scoring endpoint wide open on
# a public URL", not a claim of production-grade security.
# ---------------------------------------------------------------------------
DEMO_API_KEY = os.environ.get("DEMO_API_KEY") or None


def require_api_key(x_api_key: str = Header(default=None)):
    if DEMO_API_KEY is None:
        return  # auth disabled - local/trusted use
    if x_api_key is None or not secrets.compare_digest(x_api_key, DEMO_API_KEY):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header")

app = FastAPI(title="Fraud-Spike Detector Demo")

# Load model once at startup
model = xgb.XGBClassifier()
model.load_model(f"{OUT}/xgb_model.json")
try:
    explainer = shap.TreeExplainer(model)
except ValueError:
    explainer = None  # Falls back to XGBoost native exact TreeSHAP (pred_contribs=True)
agent_graph = build_adaptive_graph()

# Load merchant history (built from real ground-truth resolutions on the
# held-out test set) so the demo's adaptive reasoning has real track
# records to draw on, not synthetic placeholder history.
try:
    with open(f"{OUT}/merchant_history.json") as f:
        MERCHANT_HISTORY = json.load(f)
except FileNotFoundError:
    MERCHANT_HISTORY = {}

try:
    with open(f"{OUT}/category_history.json") as f:
        CATEGORY_HISTORY = json.load(f)
except FileNotFoundError:
    CATEGORY_HISTORY = {}

# A handful of representative merchant baselines (pulled from the real
# generated data) so the demo has realistic "own history" context to
# compare against - pulled from merchants.csv at startup.
try:
    merchants_df = pd.read_csv(f"{OUT}/merchants.csv")
    MERCHANT_TO_CATEGORY = dict(zip(merchants_df["merchant_id"], merchants_df["category"]))
except FileNotFoundError:
    merchants_df = pd.DataFrame()
    MERCHANT_TO_CATEGORY = {}


class ScoreRequest(BaseModel):
    merchant_id: str = "M0001"
    tx_count: float = 2
    amount_mean: float = 800
    amount_std: float = 90
    amount_max: float = 950
    n_unique_geo: int = 1
    unfamiliar_geo_frac: float = 0.0
    baseline_count_mean: float = 2.4
    baseline_amount_mean: float = 820


def score_window(req: ScoreRequest) -> dict:
    row = {
        "tx_count": req.tx_count,
        "amount_sum": req.tx_count * req.amount_mean,
        "amount_mean": req.amount_mean,
        "amount_std": req.amount_std,
        "amount_max": req.amount_max,
        "n_unique_geo": req.n_unique_geo,
        "unfamiliar_geo_frac": req.unfamiliar_geo_frac,
        "merchant_baseline_count_mean": req.baseline_count_mean,
        "merchant_baseline_amount_mean": req.baseline_amount_mean,
        "count_zscore": (req.tx_count - req.baseline_count_mean) / max(1.0, req.baseline_count_mean * 0.37),
        "amount_zscore": (req.amount_mean - req.baseline_amount_mean) / max(1.0, req.baseline_amount_mean * 0.3),
        "count_pct_change": (req.tx_count - req.baseline_count_mean) / max(1.0, req.baseline_count_mean),
        "amount_pct_change": (req.amount_mean - req.baseline_amount_mean) / max(1.0, req.baseline_amount_mean),
        "count_3h_slope": (req.tx_count - req.baseline_count_mean) / 3.0,
    }

    X = pd.DataFrame([row])[FEATURE_COLS]
    proba = float(model.predict_proba(X)[:, 1][0])
    if explainer is not None:
        shap_values = explainer.shap_values(X)
    else:
        _, shap_values = compute_shap_values(model, X)
    reasons = top_shap_reasons(shap_values[0], FEATURE_COLS, X.iloc[0].values, top_k=4)

    spike = {
        "merchant_id": req.merchant_id,
        "hour_bucket": "live-demo-window",
        "fraud_score": proba,
        "true_label": None,
        "top_reasons": reasons,
    }

    merchant_category = MERCHANT_TO_CATEGORY.get(req.merchant_id, "unknown")
    init_state = {
        "spike": spike,
        "merchant_history": MERCHANT_HISTORY,
        "category_history": CATEGORY_HISTORY,
        "merchant_category": merchant_category,
        "base_severity": "", "severity": "", "action": "",
        "alert_draft": "", "audit_trail": [], "reasoning_notes": [],
        "_explanation_text": "", "_history_record": {}, "_category_record": {},
    }
    final_state = agent_graph.invoke(init_state)

    return {
        "input": row,
        "fraud_score": proba,
        "shap_reasons": reasons,
        "base_severity": final_state["base_severity"],
        "advisory_severity": final_state["advisory_severity"],
        "advisory_only": True,
        "severity": final_state["severity"],
        "adjusted": final_state["base_severity"] != final_state["advisory_severity"],
        "action": final_state["action"],
        "alert_draft": final_state["alert_draft"],
        "reasoning_notes": final_state["reasoning_notes"],
        "audit_trail": final_state["audit_trail"],
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "merchants_with_history": len(MERCHANT_HISTORY),
        "categories_with_history": len(CATEGORY_HISTORY),
        "auth_enabled": DEMO_API_KEY is not None,
    }


@app.post("/score", dependencies=[Depends(require_api_key)])
def score(req: ScoreRequest):
    return score_window(req)


@app.get("/merchants", dependencies=[Depends(require_api_key)])
def list_merchants():
    if merchants_df.empty:
        return []
    sample = merchants_df.sample(min(10, len(merchants_df)), random_state=1)
    return sample[["merchant_id", "category", "base_daily_count", "base_amount_mean"]].to_dict(orient="records")


@app.get("/merchants_with_history", dependencies=[Depends(require_api_key)])
def merchants_with_history():
    """
    Surfaces merchants with an interesting track record (chronic false
    alarm or repeat offender), so the demo can showcase the adaptive
    layer actually changing a decision - not just the base model.
    """
    chronic_fp = []
    repeat_fraud = []
    for mid, rec in MERCHANT_HISTORY.items():
        if rec["n_flags"] >= 2 and rec.get("fp_rate") and rec["fp_rate"] >= 0.66:
            chronic_fp.append({"merchant_id": mid, **rec})
        if rec["n_confirmed_fraud"] >= 2:
            repeat_fraud.append({"merchant_id": mid, **rec})
    return {
        "chronic_false_alarm_merchants": chronic_fp[:5],
        "repeat_offender_merchants": repeat_fraud[:5],
    }


@app.get("/", response_class=HTMLResponse)
def index():
    # Never embed DEMO_API_KEY in plaintext HTML! Instead, pass only a boolean
    # flag indicating whether the UI should prompt the user for an X-API-Key
    # (stored in browser sessionStorage).
    auth_required_js = "true" if DEMO_API_KEY else "false"
    return _INDEX_HTML.replace("__AUTH_REQUIRED_JS__", auth_required_js)


_INDEX_HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Fraud-Spike Detector — Live Demo</title>
<style>
  body { font-family: -apple-system, Segoe UI, sans-serif; max-width: 900px; margin: 40px auto; padding: 0 20px; color: #1a1a2e; background: #f7f8fc; }
  h1 { font-size: 22px; }
  .card { background: white; border-radius: 12px; padding: 24px; margin-bottom: 20px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }
  label { display: block; font-size: 13px; color: #555; margin-top: 12px; margin-bottom: 4px; }
  input { width: 100%; padding: 8px 10px; border-radius: 6px; border: 1px solid #ccc; font-size: 14px; box-sizing: border-box; }
  button { margin-top: 20px; padding: 10px 24px; background: #4f46e5; color: white; border: none; border-radius: 8px; font-size: 15px; cursor: pointer; }
  button:hover { background: #4338ca; }
  .row { display: flex; gap: 16px; }
  .row > div { flex: 1; }
  .result { display: none; }
  .score-badge { display: inline-block; padding: 6px 16px; border-radius: 20px; font-weight: bold; font-size: 18px; }
  .sev-critical { background: #fee2e2; color: #b91c1c; }
  .sev-high { background: #ffedd5; color: #c2410c; }
  .sev-medium { background: #fef9c3; color: #a16207; }
  .sev-not_flagged { background: #dcfce7; color: #15803d; }
  pre { background: #f1f1f6; padding: 12px; border-radius: 8px; font-size: 12px; overflow-x: auto; }
  .reason { padding: 6px 0; border-bottom: 1px solid #eee; font-size: 13px; }
  .preset-btn { padding: 6px 12px; margin-right: 8px; margin-bottom: 8px; background: #eef2ff; color: #4338ca; border: 1px solid #c7d2fe; border-radius: 6px; cursor: pointer; font-size: 12px; }
</style>
</head>
<body>
  <h1>🔍 Fraud-Spike Detector — Live Scoring Demo</h1>
  <p style="color:#666; font-size:14px;">Enter a transaction window (or use a preset) and watch the full pipeline run: XGBoost score → SHAP explanation → LangGraph triage → routed action.</p>

  <div class="card" id="auth-card" style="display:none; border-left: 4px solid #4f46e5;">
    <label for="api_key_input" style="margin-top:0;"><b>API Key Required</b> (sent via <code>X-API-Key</code> header; kept in sessionStorage only)</label>
    <div class="row">
      <div><input id="api_key_input" type="password" placeholder="Enter DEMO_API_KEY"></div>
      <div style="flex:0;"><button style="margin-top:0;" onclick="saveApiKey()">Save</button></div>
    </div>
  </div>


  <div class="card">
    <div>
      <button class="preset-btn" onclick="preset('normal')">Normal day</button>
      <button class="preset-btn" onclick="preset('flash')">Flash sale (benign)</button>
      <button class="preset-btn" onclick="preset('velocity')">Velocity spike (fraud)</button>
      <button class="preset-btn" onclick="preset('amount')">Amount spike (fraud)</button>
      <button class="preset-btn" onclick="preset('geo')">Geo spike (fraud)</button>
    </div>
    <div id="history-presets" style="margin-top:8px;"></div>
    <div class="row">
      <div>
        <label>Merchant ID <span style="color:#888;font-weight:normal;">(try a history preset above to see adaptive reasoning kick in)</span></label>
        <input id="merchant_id" value="M0001">
        <label>Transaction count this window</label>
        <input id="tx_count" type="number" step="0.1" value="2">
        <label>Average amount (INR)</label>
        <input id="amount_mean" type="number" value="800">
        <label>Amount std dev</label>
        <input id="amount_std" type="number" value="90">
      </div>
      <div>
        <label>Max single transaction amount</label>
        <input id="amount_max" type="number" value="950">
        <label>Unique geographies this window</label>
        <input id="n_unique_geo" type="number" value="1">
        <label>Unfamiliar geo fraction (0-1)</label>
        <input id="unfamiliar_geo_frac" type="number" step="0.01" value="0.0">
      </div>
    </div>
    <div class="row">
      <div>
        <label>Merchant's baseline count (their normal)</label>
        <input id="baseline_count_mean" type="number" step="0.1" value="2.4">
      </div>
      <div>
        <label>Merchant's baseline amount (their normal)</label>
        <input id="baseline_amount_mean" type="number" value="820">
      </div>
    </div>
    <button onclick="runScore()">Score this window</button>
  </div>

  <div class="card result" id="result">
    <h2>Result</h2>
    <p>Base severity (score only): <span class="score-badge" id="base-badge">-</span></p>
    <p>Final severity (after adaptive reasoning): <span class="score-badge" id="score-badge">-</span></p>
    <div id="adjustment-note" style="font-size:13px; color:#4338ca; margin:8px 0;"></div>
    <h3>Top SHAP drivers</h3>
    <div id="reasons"></div>
    <h3>Adaptive reasoning</h3>
    <div id="reasoning-notes"></div>
    <h3>Agent alert draft</h3>
    <pre id="alert"></pre>
    <h3>Audit trail</h3>
    <pre id="trail"></pre>
  </div>

<script>
const AUTH_REQUIRED = __AUTH_REQUIRED_JS__;
if (AUTH_REQUIRED) {
  document.getElementById('auth-card').style.display = 'block';
  const saved = sessionStorage.getItem('demo_api_key');
  if (saved) document.getElementById('api_key_input').value = saved;
}
function saveApiKey() {
  const val = document.getElementById('api_key_input').value.trim();
  if (val) sessionStorage.setItem('demo_api_key', val);
  else sessionStorage.removeItem('demo_api_key');
  loadHistoryPresets();
}
function authHeaders(extra) {
  const h = Object.assign({}, extra || {});
  const key = sessionStorage.getItem('demo_api_key');
  if (key) h['X-API-Key'] = key;
  return h;
}

function preset(name) {
  const p = {
    normal:   {tx_count:2,  amount_mean:800,  amount_std:90,  amount_max:950,  n_unique_geo:1, unfamiliar_geo_frac:0.0, baseline_count_mean:2.4, baseline_amount_mean:820},
    flash:    {tx_count:12, amount_mean:810,  amount_std:220, amount_max:1350, n_unique_geo:1, unfamiliar_geo_frac:0.0, baseline_count_mean:2.4, baseline_amount_mean:820},
    velocity: {tx_count:35, amount_mean:800,  amount_std:110, amount_max:1050, n_unique_geo:1, unfamiliar_geo_frac:0.0, baseline_count_mean:2.4, baseline_amount_mean:820},
    amount:   {tx_count:8,  amount_mean:6800, amount_std:900, amount_max:9200, n_unique_geo:1, unfamiliar_geo_frac:0.0, baseline_count_mean:2.4, baseline_amount_mean:820},
    geo:      {tx_count:10, amount_mean:810,  amount_std:180, amount_max:1200, n_unique_geo:4, unfamiliar_geo_frac:0.6, baseline_count_mean:2.4, baseline_amount_mean:820},
  }[name];
  for (const k in p) document.getElementById(k).value = p[k];
}

async function loadHistoryPresets() {
  const res = await fetch('/merchants_with_history', {headers: authHeaders()});
  const data = await res.json();
  const container = document.getElementById('history-presets');
  let html = '';
  if (data.chronic_false_alarm_merchants.length) {
    const m = data.chronic_false_alarm_merchants[0];
    html += `<button class="preset-btn" style="background:#dcfce7;color:#15803d;border-color:#bbf7d0;"
      onclick="document.getElementById('merchant_id').value='${m.merchant_id}'; preset('velocity');">
      Use ${m.merchant_id} (chronic false-alarm, ${Math.round(m.fp_rate*100)}% FP rate) + velocity spike</button>`;
  }
  if (data.repeat_offender_merchants.length) {
    const m = data.repeat_offender_merchants[0];
    html += `<button class="preset-btn" style="background:#fee2e2;color:#b91c1c;border-color:#fecaca;"
      onclick="document.getElementById('merchant_id').value='${m.merchant_id}'; preset('velocity');
      document.getElementById('tx_count').value=100;">
      Use ${m.merchant_id} (repeat offender, ${m.n_confirmed_fraud} confirmed fraud) + borderline spike</button>`;
  }
  container.innerHTML = html;
}
loadHistoryPresets();

async function runScore() {
  const body = {
    merchant_id: document.getElementById('merchant_id').value,
    tx_count: parseFloat(document.getElementById('tx_count').value),
    amount_mean: parseFloat(document.getElementById('amount_mean').value),
    amount_std: parseFloat(document.getElementById('amount_std').value),
    amount_max: parseFloat(document.getElementById('amount_max').value),
    n_unique_geo: parseInt(document.getElementById('n_unique_geo').value),
    unfamiliar_geo_frac: parseFloat(document.getElementById('unfamiliar_geo_frac').value),
    baseline_count_mean: parseFloat(document.getElementById('baseline_count_mean').value),
    baseline_amount_mean: parseFloat(document.getElementById('baseline_amount_mean').value),
  };
  const res = await fetch('/score', {method:'POST', headers: authHeaders({'Content-Type':'application/json'}), body: JSON.stringify(body)});
  const data = await res.json();

  document.getElementById('result').style.display = 'block';

  const baseBadge = document.getElementById('base-badge');
  baseBadge.textContent = data.fraud_score.toFixed(3) + ' — ' + data.base_severity.toUpperCase();
  baseBadge.className = 'score-badge sev-' + data.base_severity;

  const badge = document.getElementById('score-badge');
  badge.textContent = data.severity.toUpperCase();
  badge.className = 'score-badge sev-' + data.severity;

  const noteEl = document.getElementById('adjustment-note');
  noteEl.textContent = data.adjusted
    ? '⚡ Adjusted by adaptive reasoning — see notes below'
    : 'No adjustment — base severity stands (neutral or insufficient history)';

  document.getElementById('reasons').innerHTML = data.shap_reasons.map(r =>
    `<div class="reason"><b>${r.feature}</b> = ${r.value} &nbsp; (${r.direction} risk, SHAP=${r.shap_contribution})</div>`
  ).join('');

  document.getElementById('reasoning-notes').innerHTML = data.reasoning_notes.map(n =>
    `<div class="reason">${n}</div>`
  ).join('');

  document.getElementById('alert').textContent = data.alert_draft || '(No alert — score below detection threshold; action: NO_ACTION)';
  document.getElementById('trail').textContent = JSON.stringify(data.audit_trail, null, 2);
}
</script>
</body>
</html>
"""


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
