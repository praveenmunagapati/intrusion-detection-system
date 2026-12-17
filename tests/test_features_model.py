import numpy as np
import pandas as pd
import torch

from src.features import TabularFeaturizer, ga_feature_selection, pso_feature_selection
from src.model import (
    ClassBalancedFocalLoss,
    GenAIFusionClassifier,
    compute_vae_losses,
    optimize_stage1_threshold,
    optimize_stage2_thresholds,
    predict_stage2_with_thresholds,
)


def _toy_df() -> pd.DataFrame:
    return pd.DataFrame({
        "proto": ["tcp", "udp", "tcp", "udp", "tcp", "unas"],
        "service": ["http", "dns", "http", "-", "ftp", "-"],
        "dur": [0.5, 0.01, 0.4, 0.02, 1.2, 0.005],
        "sbytes": [1500.0, 110.0, 1600.0, 120.0, 800.0, 220.0],
        "label": ["Normal", "Generic", "Normal", "DoS", "Exploits", "DoS"],
    })


def test_featurizer_fit_transform_and_json_roundtrip(tmp_path):
    df = _toy_df()
    feat = TabularFeaturizer.fit(df, numeric_cols=["dur", "sbytes"], categorical_cols=["proto", "service"])
    x_df = feat.transform_df(df)
    assert x_df.shape == (len(df), feat.num_features)

    feat.set_selected_indices([0, 2, 4])
    path = tmp_path / "featurizer.json"
    feat.save(path)
    loaded = TabularFeaturizer.load(path)
    x_one = loaded.transform_one({"proto": "tcp", "service": "unknown", "dur": 0.5, "sbytes": 1500.0})
    assert x_one.shape == (3,)
    assert np.isfinite(x_one).all()


def test_evolutionary_selectors_return_valid_nonempty_subsets():
    rng = np.random.default_rng(7)
    x_tr = rng.normal(size=(80, 10)).astype(np.float32)
    y_tr = (x_tr[:, 0] + 0.5 * x_tr[:, 1] > 0).astype(np.int64)
    x_va = rng.normal(size=(40, 10)).astype(np.float32)
    y_va = (x_va[:, 0] + 0.5 * x_va[:, 1] > 0).astype(np.int64)

    pso_res = pso_feature_selection(x_tr, y_tr, x_va, y_va, pop_size=8, n_iter=5, seed=7)
    ga_res = ga_feature_selection(x_tr, y_tr, x_va, y_va, pop_size=8, n_iter=5, seed=7)
    assert 1 <= pso_res["n_selected"] <= 10
    assert 1 <= ga_res["n_selected"] <= 10


def test_fusion_model_forward_and_losses():
    m = GenAIFusionClassifier(num_features=12, num_classes=4, d_model=32, n_layers=2, n_heads=4, dim_feedforward=64,
                              latent_dim=8, vae_hidden_1=32, vae_hidden_2=16, fusion_dim=32)
    xb = torch.randn(6, 12)
    yb = torch.tensor([0, 1, 2, 3, 0, 1], dtype=torch.long)
    logits, x_hat, mu, logvar = m(xb)
    assert logits.shape == (6, 4)
    assert x_hat.shape == (6, 12)
    assert mu.shape == (6, 8)
    assert logvar.shape == (6, 8)

    loss_fn = ClassBalancedFocalLoss([20, 10, 5, 2], gamma=2.0)
    l_recon, l_kl = compute_vae_losses(xb, x_hat, mu, logvar)
    total = loss_fn(logits, yb) + 0.05 * (l_recon + l_kl)
    assert torch.isfinite(total)


def test_threshold_optimization_and_tiebreak():
    p_atk = np.array([0.05, 0.12, 0.72, 0.85, 0.91, 0.96])
    y_bin = np.array([0, 0, 0, 1, 1, 1])
    s1 = optimize_stage1_threshold(p_atk, y_bin, t_min=0.70, t_max=0.90, min_precision=0.95)
    assert s1["threshold"] >= 0.70
    assert s1["val_precision"] >= 0.95

    probs2 = np.array([[0.60, 0.30, 0.10], [0.15, 0.45, 0.40], [0.20, 0.25, 0.55]])
    y2 = np.array([0, 1, 2])
    s2 = optimize_stage2_thresholds(probs2, y2, num_classes=3)
    preds = predict_stage2_with_thresholds(probs2, s2["thresholds"])
    assert preds.tolist() == [0, 1, 2]
