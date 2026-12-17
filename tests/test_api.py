"""API and NumPy-PyTorch parity tests (require trained model in models/)."""
import json

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.main import app, predictor
from src.model import GenAIFusionClassifier

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["classes"] >= 2


def test_schema_endpoint():
    r = client.get("/schema")
    assert r.status_code == 200
    body = r.json()
    assert predictor.normal_label in body["labels"]
    assert len(body["selected_features"]) == predictor.feat.num_features


def test_predict_logs_and_returns_calibrated_output(tmp_path, monkeypatch):
    monkeypatch.setattr("app.main.LOG_PATH", tmp_path / "p.jsonl")
    examples = predictor.config.get("class_examples", {})
    sample = next(iter(examples.values())) if examples else {"proto": "tcp", "service": "http", "state": "FIN"}
    r = client.post("/predict", json={"features": sample})
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in predictor.labels
    assert 0.0 <= body["confidence"] <= 1.0
    assert 0.0 <= body["attack_probability"] <= 1.0
    assert len(body["top_k"]) <= 3
    assert (tmp_path / "p.jsonl").exists()


@pytest.mark.parametrize("payload", [{}, {"features": {}}, {"records": []}])
def test_predict_rejects_bad_input(payload):
    endpoint = "/predict/batch" if "records" in payload else "/predict"
    assert client.post(endpoint, json=payload).status_code == 422


def test_normal_and_attack_examples_classify_sensibly():
    examples = predictor.config.get("class_examples", {})
    if "Normal" in examples:
        out_norm = predictor.predict(examples["Normal"])
        assert out_norm["prediction"] == "Normal"
    attack_keys = [k for k in examples if k != "Normal"]
    if attack_keys:
        out_atk = predictor.predict(examples[attack_keys[0]])
        assert out_atk["attack_probability"] >= 0.5


def test_numpy_matches_pytorch():
    cfg = json.load(open("models/config.json"))
    mp = cfg["model_params"]
    d = cfg["num_features"]
    examples = list(cfg.get("class_examples", {}).values())[:4]
    if not examples:
        examples = [{"proto": "tcp", "service": "http", "state": "FIN"}]
    x_sel = predictor.feat.transform_records(examples)
    xb = torch.from_numpy(x_sel)

    m1 = GenAIFusionClassifier(
        num_features=d, num_classes=2, d_model=int(mp["d_model"]), n_layers=int(mp["n_layers"]),
        n_heads=int(mp["n_heads"]), dim_feedforward=int(mp["dim_feedforward"]),
        transformer_dropout=float(mp["transformer_dropout"]), latent_dim=int(mp["latent_dim"]),
        vae_hidden_1=int(mp["vae_hidden_1"]), vae_hidden_2=int(mp["vae_hidden_2"]),
        fusion_dim=int(mp["fusion_dim"]), fusion_dropout=float(mp["fusion_dropout"]),
    )
    m1.load_state_dict(torch.load("models/stage1.pt", map_location="cpu"))
    m1.eval()

    m2 = GenAIFusionClassifier(
        num_features=d, num_classes=len(cfg["attack_labels"]), d_model=int(mp["d_model"]),
        n_layers=int(mp["n_layers"]), n_heads=int(mp["n_heads"]), dim_feedforward=int(mp["dim_feedforward"]),
        transformer_dropout=float(mp["transformer_dropout"]), latent_dim=int(mp["latent_dim"]),
        vae_hidden_1=int(mp["vae_hidden_1"]), vae_hidden_2=int(mp["vae_hidden_2"]),
        fusion_dim=int(mp["fusion_dim"]), fusion_dropout=float(mp["fusion_dropout"]),
    )
    m2.load_state_dict(torch.load("models/stage2.pt", map_location="cpu"))
    m2.eval()

    with torch.no_grad():
        p1 = torch.softmax(m1.predict_logits(xb) / float(cfg["T1"]), dim=1).numpy()
        p2 = torch.softmax(m2.predict_logits(xb) / float(cfg["T2"]), dim=1).numpy()
    expected = np.empty((len(x_sel), 1 + len(cfg["attack_labels"])), dtype=np.float32)
    expected[:, 0] = p1[:, 0]
    expected[:, 1:] = p1[:, 1:2] * p2

    actual = predictor.predict_proba(examples)
    assert np.allclose(actual, expected, atol=1e-5)
