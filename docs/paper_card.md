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
- **Preprocessing & Evolutionary Feature Selection:** One-hot encode categorical attributes + z-score standardize continuous features strictly on the training split, then select a compact discriminative subset using wrapper-based Binary PSO and/or Genetic Algorithm (`F = (1 - F1_macro) + lambda * |x| / D`, Eqs. 1–6).
- **Generative-AI Fusion Backbone (parallel branches):**
  - *Feature-Token Transformer:* projects each scalar feature `x_j` into a `d_model=96` token, processes through 2 Transformer encoder layers (`4` heads, `dim_feedforward=256`, GELU, LayerNorm, dropout `0.1`), and mean-pools tokens into `h_T`.
  - *Variational Autoencoder (VAE):* encoder (`256 -> 128 -> mu, logvar` of dim `32`), reparameterization `z`, and decoder (`128 -> 256 -> D`) producing reconstruction `x_hat` regularized via `beta * (L_recon + L_KL)`.
  - *Gated Fusion:* `h_f = sigmoid(W_g [h_T, z]) * MLP([h_T, z])` (Eq. 11).
- **Two-Stage Hierarchical Decision Architecture:**
  - *Stage-1 (Binary Routing):* classifies `Normal` vs `Attack` using Class-Balanced Focal Loss + precision-first threshold `tau_1` (`0.70-0.90`).
  - *Stage-2 (Conditional Attack Categorization):* trained exclusively on attack samples with SMOTE oversampling + stronger Class-Balanced Focal Loss + OVR per-class thresholds `{tau_c}` (`0.10-0.90`) with deterministic max-probability tie-breaking.
- **Calibration:** Post-hoc Temperature Scaling (`T_1`, `T_2`) fitted on validation logits via L-BFGS minimizing NLL.

## 4. Training recipe
| Setting | Paper value | Our value (`params.yaml`) | Notes |
|---|---|---|---|
| PSO / GA pop & iters | pop=30, iter=40 | pop=30, iter=40 | Wrapper evaluation on stratified subset (`<=12k` rows) |
| Transformer | d=96, 2 layers, 4 heads, ffn=256 | d=96, 2 layers, 4 heads, ffn=256 | Matches Table 7 |
| VAE | 256->128->32, MSE, beta=0.05 | 256->128->32, MSE, beta=0.05 | Matches Table 8 |
| Optimizer / LR / BS | AdamW, lr=0.002, wd=1e-4, bs=512 | AdamW, lr=0.002, wd=1e-4, bs=512 | Matches Table 6 |
| Epochs / patience | 25–30 epochs, patience=6 | 25 (S1) / 30 (S2), patience=6 | Early stopping on val macro-F1 (Alg. 1) |
| Loss | CB-Focal + beta*(L_recon + L_KL) | CB-Focal + 0.05*(L_recon + L_KL) | Gamma 1.5 (S1), 2.5 (S2) |
| Calibration | L-BFGS Temperature Scaling | L-BFGS Temperature Scaling | Fitted strictly on validation logits |

## 5. Numbers to reproduce
| Dataset | Paper Accuracy | Paper Macro-F1 | Paper MCC | Paper Brier |
|---|---|---|---|---|
| UNSW-NB15 (10-class) | 0.9404 | 0.9346 | 0.9106 | 0.1355 |
| NSL-KDD (5-class) | 0.7774 | 0.6035 | 0.6683 | 0.3986 |

## 6. Assumptions & deployment adaptations
- Pure NumPy inference in `src/predictor.py` (`eval` mode uses deterministic VAE latent mean `mu` + identical Transformer/GatedFusion/Calibration math), eliminating PyTorch from the Docker serving image so it fits Render's free 512 MB RAM tier.
- Stage-2 SMOTE oversampling caps minority upsampling (`smote_max_per_class: 12000`) for tractable CPU training while preserving realistic imbalanced validation and test sets.
- Evolutionary wrapper uses a fast `DecisionTreeClassifier` on a stratified training/validation subset with bitmask memoization for deterministic, leak-free selection.
