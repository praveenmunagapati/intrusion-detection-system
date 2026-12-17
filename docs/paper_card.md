# Paper Card — Two-Stage Generative-AI Fusion IDS

**Paper:** *A two-stage generative-AI fusion intrusion detection system for calibrated and reliable cloud security* (Ganesh, Khade, Taiwade & Deshmukh, *Scientific Reports*, 2026) — https://doi.org/10.1038/s41598-026-51527-6

## 1. Problem (one sentence, in the operator's words)
We need to detect cloud network intrusions and classify rare attack families from tabular flow telemetry while keeping false alarms low and probability estimates well-calibrated.

## 2. Input -> output
| | |
|---|---|
| Input | Tabular network flow features (42 features in UNSW-NB15; 41 features in NSL-KDD) |
| Output | Calibrated class prediction (`Normal` or specific attack category), stage-1 routing score, calibrated class probabilities |
| Label set (UNSW-NB15, 10-class) | `Normal`, `Generic`, `Exploits`, `Fuzzers`, `DoS`, `Reconnaissance`, `Analysis`, `Backdoor`, `Shellcode`, `Worms` |
| Label set (NSL-KDD, 5-class) | `Normal`, `DoS`, `Probe`, `Privilege`, `Access` |

## 3. Method
- **Preprocessing & Evolutionary Feature Selection:** Signed `log1p` transform on continuous features + z-score standardization + one-hot encoding (top 12 categories/col) fitted strictly on the training split, then wrapper feature selection via Binary PSO / Genetic Algorithm (`F = (1 - F1) + lambda * |x| / D`, Eqs. 1–6).
- **Generative-AI Fusion Backbone (parallel branches):**
  - *Feature-Token Transformer:* projects each scalar feature `x_j` into a `d_model=48` token, processes through Transformer encoder layer(s) (`4` heads, `dim_feedforward=96`, GELU, LayerNorm), and applies attention pooling into `h_T`.
  - *Variational Autoencoder (VAE):* encoder (`384 -> 192 -> mu, logvar` of dim `48`, with LayerNorm), reparameterization `z`, and decoder (`192 -> 384 -> D`) producing reconstruction `x_hat` regularized via `beta * (L_recon + L_KL)`.
  - *Gated Fusion:* `h_f = sigmoid(W_g [h_T, z]) * MLP([h_T, z]) + W_skip x` (Eq. 11).
- **Two-Stage Hierarchical Decision Architecture:**
  - *Stage-1 (Binary Routing):* classifies `Normal` vs `Attack` using Class-Balanced Focal Loss + precision-first threshold `tau_1` (`0.55-0.90`, `min_precision=0.96`).
  - *Stage-2 (Conditional Attack Categorization):* trained exclusively on attack samples with SMOTE oversampling + Class-Balanced Focal Loss + OVR / coordinate-refined class thresholds `{tau_c}` (`0.10-0.90`) with deterministic max-probability tie-breaking.
- **Calibration:** Post-hoc Temperature Scaling (`T_1`, `T_2`) fitted on validation logits via L-BFGS minimizing NLL.

## 4. Training recipe & observed local results (UNSW-NB15)
| Setting | Paper value | Local CPU value (`params.yaml`) | Notes |
|---|---|---|---|
| GA pop & iters | pop=30, iter=40 | pop=20, iter=20 (`lambda=0.005`) | Selected `41/72` features (cost `0.3673`) |
| Transformer | d=96, 2 layers, 4 heads, ffn=256 | d=48, 1 layer, 4 heads, ffn=96 | Attention pooling, CPU-tractable |
| VAE | 384->192->48 (MSE, beta=0.05) | 384->192->48 (MSE, beta=0.05) | Matches paper page 10 + LayerNorm |
| Optimizer / LR / BS | AdamW, lr=0.002, wd=1e-4, bs=512 | AdamW + CosineLR, lr=0.003, bs=512 | `max_epoch_samples=45000` |
| Epochs / patience | 25–30 epochs, patience=6 | 14 (S1) / 20 (S2), patience=6 | Early stopping on `0.5*acc + 0.5*macro_f1` |
| SMOTE / CB-Focal | Attack-only SMOTE + CB-Focal | `smote_max_per_class=1800`, `gamma=1.0` | Preserves calibration (`ECE=0.0091`) |
| Calibration | L-BFGS Temperature Scaling | `T1=0.6306`, `T2=0.8638`, `tau_1=0.5544` | Fitted strictly on validation logits |

## 5. Observed evaluation (52,603 held-out UNSW-NB15 test flows)
| Model | Accuracy | Macro-F1 | AUC-ROC | Brier | ECE | Stage-1 Prec / Rec |
|---|---|---|---|---|---|---|
| Random Forest baseline | 0.8253 | 0.5903 | 0.9544 | 0.2252 | 0.0135 | 0.9673 / 0.9715 |
| Two-Stage GenAI Fusion (`@champion`) | 0.8067 | 0.5607 | 0.9652 | 0.2433 | 0.0091 | 0.9621 / 0.9525 |

## 6. Assumptions & deployment adaptations
- Pure NumPy inference in `src/predictor.py` (`eval` mode uses deterministic VAE latent mean `mu` + identical Transformer/GatedFusion/Calibration math), eliminating PyTorch from the Docker serving image (`~1.68 MB` weights, `~1.45 ms/sample`) so it fits Render's free 512 MB RAM tier.
- Signed `log1p` transform precedes z-score standardization so heavy-tailed network traffic rates/byte counts (`0` to `6e9`) remain well-conditioned for the VAE and Transformer.
