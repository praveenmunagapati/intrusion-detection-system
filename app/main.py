"""CloudIDS-Fusion API: serve the Two-Stage Generative-AI Fusion IDS model.

GET  /               interactive web UI with traffic flow presets
GET  /health         liveness, model metadata, and calibration parameters
GET  /schema         expected input features, labels, and class preset examples
POST /predict        classify a single network flow record (Normal vs attack category)
POST /predict/batch  classify a batch of network flow records
Every prediction is appended to logs/predictions.jsonl for drift monitoring.
"""
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, model_validator

from src.predictor import Predictor

MODEL_DIR = os.getenv("MODEL_DIR", "models")
LOG_PATH = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))
logging.basicConfig(level=logging.INFO, format='{"level":"%(levelname)s","msg":%(message)s}')
log = logging.getLogger("cloud_ids_fusion")

app = FastAPI(
    title="CloudIDS-Fusion",
    version="1.0.0",
    description=(
        "Two-stage Generative-AI Fusion Intrusion Detection System "
        "(Feature-Token Transformer + VAE + Gated Fusion + Temperature Scaling & "
        "Threshold Optimization; Ganesh et al., Scientific Reports, 2026)."
    ),
)
predictor = Predictor(MODEL_DIR)


class FlowRequest(BaseModel):
    features: dict[str, Any] = Field(..., min_length=1)

    @model_validator(mode="before")
    @classmethod
    def accept_flat_or_wrapped(cls, data: Any) -> Any:
        if isinstance(data, dict) and "features" not in data and data:
            return {"features": data}
        return data


class BatchFlowRequest(BaseModel):
    records: list[dict[str, Any]] = Field(..., min_length=1, max_length=2048)


class Prediction(BaseModel):
    prediction: str
    is_attack: bool
    attack_probability: float
    confidence: float
    routed_to_stage2: bool
    top_k: list[dict]
    latency_ms: float
    model_run_id: str


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _log_prediction(feat: dict[str, Any], out: dict[str, Any], latency_ms: float) -> None:
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "prediction": out["prediction"],
        "is_attack": out["is_attack"],
        "attack_probability": out["attack_probability"],
        "confidence": out["confidence"],
        "latency_ms": latency_ms,
        "sbytes": _safe_float(feat.get("sbytes", feat.get("src_bytes", 0.0))),
        "rate": _safe_float(feat.get("rate", feat.get("count", 0.0))),
        "smean": _safe_float(feat.get("smean", feat.get("dst_bytes", 0.0))),
    }
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(record) + "\n")
    log.info(json.dumps(record))


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_run_id": predictor.config.get("mlflow_run_id", "local"),
        "data_source": predictor.config.get("data_source", "unknown"),
        "classes": len(predictor.labels),
        "num_features": predictor.feat.num_features,
        "T1": predictor.t1,
        "T2": predictor.t2,
        "tau_1": predictor.tau1,
    }


@app.get("/schema")
def schema():
    return {
        "labels": predictor.labels,
        "normal_label": predictor.normal_label,
        "attack_labels": predictor.attack_labels,
        "numeric_cols": predictor.feat.numeric_cols,
        "categorical_cols": predictor.feat.categorical_cols,
        "selected_features": predictor.feat.selected_feature_names,
        "calibration": {
            "T1": predictor.t1,
            "T2": predictor.t2,
            "tau_1": predictor.tau1,
            "tau_2": predictor.tau2.tolist(),
        },
        "class_examples": predictor.config.get("class_examples", {}),
    }


@app.post("/predict", response_model=Prediction)
def predict(req: FlowRequest):
    t0 = time.perf_counter()
    out = predictor.predict(req.features)
    latency = round((time.perf_counter() - t0) * 1000.0, 2)
    _log_prediction(req.features, out, latency)
    return {**out, "latency_ms": latency, "model_run_id": predictor.config.get("mlflow_run_id", "local")}


@app.post("/predict/batch")
def predict_batch(req: BatchFlowRequest):
    t0 = time.perf_counter()
    out = predictor.predict_batch(req.records)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    results = []
    for i, rec in enumerate(req.records):
        probs = out["probs"][i]
        pred_label = out["predicted_labels"][i]
        pred_idx = predictor.labels.index(pred_label)
        item = {
            "prediction": pred_label,
            "is_attack": bool(out["is_attack"][i]),
            "attack_probability": round(float(out["p1_attack"][i]), 4),
            "confidence": round(float(probs[pred_idx]), 4),
        }
        results.append(item)
    attacks = sum(1 for r in results if r["is_attack"])
    return {
        "total": len(results),
        "attacks_detected": attacks,
        "attack_rate": round(attacks / len(results), 4),
        "total_latency_ms": total_ms,
        "results": results,
    }


@app.get("/", response_class=HTMLResponse)
def home():
    examples = predictor.config.get("class_examples", {})
    examples_json = json.dumps(examples)
    tau1 = predictor.tau1
    source = predictor.config.get("data_source", "ids")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CloudIDS-Fusion | Two-Stage Generative-AI IDS</title>
<style>
  :root {{ --bg:#0b1120; --card:#111827; --border:#1f2937; --text:#e5e7eb; --muted:#9ca3af;
           --accent:#38bdf8; --ok:#22c55e; --bad:#ef4444; }}
  body {{ font-family: system-ui, -apple-system, sans-serif; background:var(--bg); color:var(--text);
          max-width:920px; margin:32px auto; padding:0 16px; line-height:1.5; }}
  h1 {{ margin:0 0 6px; font-size:1.65rem; }}
  .sub {{ color:var(--muted); margin:0 0 20px; font-size:.95rem; }}
  .grid {{ display:grid; grid-template-columns:1.2fr .9fr; gap:18px; }}
  @media (max-width:780px) {{ .grid {{ grid-template-columns:1fr; }} }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; }}
  .presets {{ display:flex; flex-wrap:wrap; gap:6px; margin:8px 0 12px; }}
  .preset {{ background:#1e293b; color:var(--text); border:1px solid #334155;
             border-radius:6px; padding:5px 10px; cursor:pointer; font-size:.82rem; }}
  .preset:hover {{ border-color:var(--accent); color:var(--accent); }}
  textarea {{ width:100%; height:290px; background:#090d16; color:#cbd5e1; border:1px solid #334155;
              border-radius:8px; padding:10px; font-family:ui-monospace,monospace;
              font-size:.82rem; box-sizing:border-box; }}
  button.run {{ margin-top:10px; width:100%; padding:11px; background:var(--accent); color:#04111d;
                font-weight:700; border:none; border-radius:8px; cursor:pointer; font-size:.95rem; }}
  .badge {{ display:inline-block; padding:4px 10px; border-radius:999px; font-weight:700; font-size:.85rem; }}
  .badge.ok {{ background:rgba(34,197,94,.16); color:var(--ok); }}
  .badge.bad {{ background:rgba(239,68,68,.18); color:var(--bad); }}
  .kv {{ display:flex; justify-content:space-between; padding:6px 0;
         border-bottom:1px solid var(--border); font-size:.9rem; }}
  .bar-row {{ margin:8px 0; }}
  .bar-label {{ display:flex; justify-content:space-between; font-size:.84rem; margin-bottom:3px; }}
  .bar-track {{ height:8px; background:#1e293b; border-radius:999px; overflow:hidden; }}
  .bar-fill {{ height:100%; background:var(--accent); }}
  a {{ color:var(--accent); text-decoration:none; }}
</style>
</head>
<body>
  <h1>CloudIDS-Fusion</h1>
  <p class="sub">
    Two-Stage Generative-AI Fusion IDS (Feature-Token Transformer + VAE + Gated Fusion + Temperature Scaling).
    Dataset: <code>{source}</code> | Stage-1 &tau;<sub>1</sub> = <code>{tau1}</code>
  </p>
  <div class="grid">
    <div class="card">
      <strong>1. Choose a sample traffic flow or edit JSON</strong>
      <div class="presets" id="presets"></div>
      <textarea id="flow"></textarea>
      <button class="run" onclick="detect()">Analyze Network Flow</button>
    </div>
    <div class="card">
      <strong>2. Calibrated Two-Stage Decision</strong>
      <div id="result" style="margin-top:12px;color:var(--muted)">Select a flow and click Analyze Network Flow.</div>
    </div>
  </div>
  <p style="margin-top:16px;font-size:.9rem">
    <a href="docs">OpenAPI Docs</a> &middot; <a href="health">Health</a> &middot; <a href="schema">Feature Schema</a>
  </p>
<script>
const EXAMPLES = {examples_json};
const presetsEl = document.getElementById('presets');
const flowEl = document.getElementById('flow');
const names = Object.keys(EXAMPLES);
names.forEach((name, idx) => {{
  const b = document.createElement('button');
  b.className = 'preset';
  b.textContent = name;
  b.onclick = () => {{ flowEl.value = JSON.stringify(EXAMPLES[name], null, 2); detect(); }};
  presetsEl.appendChild(b);
  if (idx === 0) flowEl.value = JSON.stringify(EXAMPLES[name], null, 2);
}});
async function detect() {{
  const resEl = document.getElementById('result');
  try {{
    const payload = JSON.parse(flowEl.value);
    const r = await fetch('predict', {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{features: payload}})
    }});
    const d = await r.json();
    if (!r.ok) {{ resEl.textContent = JSON.stringify(d, null, 2); return; }}
    const cls = d.is_attack ? 'bad' : 'ok';
    const bars = (d.top_k || []).map(x => `
      <div class="bar-row">
        <div class="bar-label"><span>${{x.label}}</span><span>${{(x.score * 100).toFixed(2)}}%</span></div>
        <div class="bar-track"><div class="bar-fill" style="width:${{Math.max(2, x.score * 100)}}%"></div></div>
      </div>`).join('');
    resEl.innerHTML = `
      <div style="margin-bottom:12px"><span class="badge ${{cls}}">${{d.prediction}}</span></div>
      <div class="kv"><span>Stage-1 Routed</span>
        <strong>${{d.routed_to_stage2 ? 'Attack -> Stage-2' : 'Normal (Stage-1)'}}</strong></div>
      <div class="kv"><span>Attack Prob (calibrated)</span>
        <strong>${{(d.attack_probability * 100).toFixed(2)}}%</strong></div>
      <div class="kv"><span>Class Confidence</span><strong>${{(d.confidence * 100).toFixed(2)}}%</strong></div>
      <div class="kv"><span>Inference Latency</span><strong>${{d.latency_ms}} ms</strong></div>
      <div style="margin-top:12px"><strong>Top Calibrated Posteriors</strong>${{bars}}</div>`;
  }} catch (err) {{
    resEl.textContent = 'Error: ' + err.message;
  }}
}}
if (names.length > 0) detect();
</script>
</body>
</html>"""
