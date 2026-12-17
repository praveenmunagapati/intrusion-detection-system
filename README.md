# CloudIDS-Fusion — Two-Stage Generative-AI Fusion Intrusion Detection System

Production implementation of **Ganesh, Khade, Taiwade & Deshmukh (2026)**,
[*A two-stage generative-AI fusion intrusion detection system for calibrated and reliable cloud security*](https://doi.org/10.1038/s41598-026-51527-6) (*Scientific Reports*, 16:20680).

```
paper -> preprocess & PSO/GA feature selection -> Stage-1 (Normal vs Attack) + Stage-2 (SMOTE + Attack types) -> L-BFGS calibration & thresholds -> gate -> FastAPI (NumPy) -> Docker -> Render
```

## Architecture highlights

1. **Leak-free tabular preprocessing + PSO/GA feature selection** (`src/features.py`): one-hot encoding and z-score standardization fitted strictly on the training split, followed by Binary PSO and/or Genetic Algorithm wrapper feature selection minimizing `(1 - macro_F1) + lambda * |x| / D`.
2. **Generative-AI Fusion backbone** (`src/model.py`):
   - **Feature-Token Transformer**: scalar features projected to learnable tokens (`d_model=96`, 2 layers, 4 heads, FFN `256`, GELU, LayerNorm, mean pooling).
   - **Variational Autoencoder (VAE)**: `256 -> 128 -> 32` latent distribution (`mu, logvar`) with decoder reconstruction (`MSE`) and KL regularization (`beta = 0.05`).
   - **Gated Fusion**: `h_f = sigmoid(W_g [h_T, z]) * MLP([h_T, z])`.
3. **Two-stage hierarchical decision & calibration** (`src/train.py`):
   - **Stage-1** separates `Normal` vs `Attack` using Class-Balanced Focal Loss, L-BFGS temperature scaling (`T1`), and a precision-first routing threshold (`tau_1 in [0.70, 0.90]`).
   - **Stage-2** trains exclusively on attack samples balanced with **SMOTE** + stronger Class-Balanced Focal Loss, temperature scaling (`T2`), and OVR per-class thresholds (`{tau_c}`).
4. **Pure NumPy serving** (`src/predictor.py`, `app/main.py`): exports `models/weights.npz` + `models/featurizer.json` so inference runs in NumPy with zero PyTorch dependency, fitting Render's free 512 MB tier.

## Repo map

| Path | What it is |
|---|---|
| `docs/paper_card.md` | Implementation spec derived from `paper/s41598-026-51527-6.pdf` |
| `params.yaml` | Dataset source (`unsw_nb15` / `nsl_kdd` / `sample`), PSO/GA, Transformer, VAE, calibration & gate params |
| `dvc.yaml` | Reproducible pipeline: `prepare -> baseline -> train -> evaluate -> gate` |
| `src/prepare.py` | Downloads UNSW-NB15 / NSL-KDD (or synthetic `sample`) and writes stratified `train/val/test` splits |
| `src/features.py` | JSON-serializable `TabularFeaturizer` + Binary PSO & GA wrapper feature selection |
| `src/model.py` | Feature-Token Transformer, VAE, Gated Fusion, CB-Focal loss, L-BFGS calibration & thresholds |
| `src/baseline.py` | Random Forest baseline with paper metrics |
| `src/train.py` | Two-stage training + attack-only SMOTE + calibration + MLflow logging |
| `src/evaluate.py` | Accuracy, macro/weighted F1, MCC, Kappa, AUC-ROC, AUC-PR, Brier score, ECE, Stage-1 FPR/FNR |
| `src/gate.py` | Release gate + MLflow `@champion` registration (`cloud-ids-fusion`) |
| `src/predictor.py` | NumPy-only two-stage inference matching PyTorch within `1e-5` |
| `app/main.py` | FastAPI service: `/`, `/health`, `/schema`, `/predict`, `/predict/batch`, `/docs` |
| `monitoring/` | Live traffic simulator + Evidently data-drift report |
| `deploy/` | Stages `@champion` + NumPy serving stack for Render (`push_to_render.py`) |

## Quick start

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 1. Run full pipeline (default: unsw_nb15 in params.yaml; use source: sample for quick offline smoke test)
dvc repro
dvc metrics show

# 2. Run tests & lint
pytest -q
ruff check src app monitoring tests deploy scripts

# 3. Serve locally
uvicorn app.main:app --reload --port 8000     # http://localhost:8000 and /docs

# 4. Drift monitoring
python -m monitoring.simulate_traffic --n 200
python -m monitoring.simulate_traffic --n 200 --drift
python -m monitoring.drift_report --tail 200

# 5. Stage and deploy @champion to Render
python -m deploy.push_to_render --dry-run
python -m deploy.push_to_render
```
