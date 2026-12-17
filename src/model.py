"""Two-Stage Generative-AI Fusion IDS architecture, loss, calibration, and thresholding.

Implements Ganesh et al. (2026), Scientific Reports:
  * Feature-Token Transformer Encoder (Eq. 7, Table 7)
  * Variational Autoencoder (VAE) branch with reparameterization (Eqs. 8-10, Table 8)
  * Gated Fusion of Transformer and VAE representations (Eq. 11)
  * Class-Balanced Focal Loss + beta * (L_Recon + L_KL) (Eq. 17)
  * Post-hoc Temperature Scaling via L-BFGS on validation logits (Eqs. 19-20)
  * Stage-1 precision-first routing threshold tau_1 & Stage-2 OVR thresholds {tau_c} (Eqs. 21-22)

Note: Uses nn.GELU(approximate="tanh") and explicit attention projections so src/predictor.py
can reproduce the exact forward pass in pure NumPy without PyTorch or SciPy.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score
from torch import nn


class FeatureTokenEmbedding(nn.Module):
    """Project each scalar feature x_j into a learnable d_model token."""

    def __init__(self, num_features: int, d_model: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_features, d_model))
        self.bias = nn.Parameter(torch.zeros(num_features, d_model))
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)


class TransformerBlock(nn.Module):
    """Explicit multi-head self-attention + GELU FFN block (1-to-1 NumPy parity)."""

    def __init__(self, d_model: int, n_heads: int, dim_feedforward: int, dropout: float):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout_p = float(dropout)
        self.attn_drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.act = nn.GELU(approximate="tanh")
        self.ffn_drop = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, seq, _ = x.shape
        q = self.q_proj(x).view(b, seq, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(b, seq, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(b, seq, self.n_heads, self.d_head).transpose(1, 2)

        ctx = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout_p if self.training else 0.0
        )
        ctx = ctx.transpose(1, 2).contiguous().view(b, seq, self.d_model)
        x = self.norm1(x + self.attn_drop(self.out_proj(ctx)))

        ffn = self.linear2(self.ffn_drop(self.act(self.linear1(x))))
        return self.norm2(x + self.ffn_drop(ffn))


class FeatureTokenTransformer(nn.Module):
    """Feature-Token Transformer encoder with mean pooling across tokens (Eq. 7)."""

    def __init__(
        self,
        num_features: int,
        d_model: int = 96,
        n_layers: int = 2,
        n_heads: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.tokenizer = FeatureTokenEmbedding(num_features, d_model)
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, dim_feedforward, dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.pool = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenizer(x)
        for layer in self.layers:
            tokens = layer(tokens)
        tokens = self.final_norm(tokens)
        weights = torch.softmax(self.pool(tokens), dim=1)
        return (weights * tokens).sum(dim=1)


class TabularVAE(nn.Module):
    """Variational Autoencoder branch (Eqs. 8-10, Table 8)."""

    def __init__(
        self,
        num_features: int,
        hidden_1: int = 256,
        hidden_2: int = 128,
        latent_dim: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.enc1 = nn.Linear(num_features, hidden_1)
        self.enc1_norm = nn.LayerNorm(hidden_1)
        self.enc2 = nn.Linear(hidden_1, hidden_2)
        self.enc2_norm = nn.LayerNorm(hidden_2)
        self.drop = nn.Dropout(dropout)
        self.act = nn.GELU(approximate="tanh")
        self.fc_mu = nn.Linear(hidden_2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_2, latent_dim)

        self.dec1 = nn.Linear(latent_dim, hidden_2)
        self.dec2 = nn.Linear(hidden_2, hidden_1)
        self.dec_out = nn.Linear(hidden_1, num_features)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.drop(self.act(self.enc1_norm(self.enc1(x))))
        h = self.drop(self.act(self.enc2_norm(self.enc2(h))))
        mu = self.fc_mu(h)
        logvar = torch.clamp(self.fc_logvar(h), min=-10.0, max=10.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.act(self.dec1(z))
        h = self.act(self.dec2(h))
        return self.dec_out(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return z, x_hat, mu, logvar


class GatedFusion(nn.Module):
    """Sigmoid-gated adaptive fusion of Transformer, VAE, and residual tabular features (Eq. 11)."""

    def __init__(self, in_dim: int, num_features: int, fusion_dim: int = 128, dropout: float = 0.15):
        super().__init__()
        self.gate = nn.Linear(in_dim, fusion_dim)
        self.fc1 = nn.Linear(in_dim, fusion_dim)
        self.f_norm = nn.LayerNorm(fusion_dim)
        self.act = nn.GELU(approximate="tanh")
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(fusion_dim, fusion_dim)
        self.input_skip = nn.Linear(num_features, fusion_dim)

    def forward(self, h_t: torch.Tensor, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([h_t, z], dim=-1)
        g = torch.sigmoid(self.gate(cat))
        f = self.fc2(self.drop(self.act(self.f_norm(self.fc1(cat)))))
        return g * f + self.input_skip(x)


class GenAIFusionClassifier(nn.Module):
    """Unified Generative-AI Fusion backbone + linear head for Stage-1 or Stage-2."""

    def __init__(
        self,
        num_features: int,
        num_classes: int,
        d_model: int = 96,
        n_layers: int = 2,
        n_heads: int = 4,
        dim_feedforward: int = 256,
        transformer_dropout: float = 0.1,
        latent_dim: int = 32,
        vae_hidden_1: int = 256,
        vae_hidden_2: int = 128,
        fusion_dim: int = 128,
        fusion_dropout: float = 0.15,
    ):
        super().__init__()
        self.transformer = FeatureTokenTransformer(
            num_features=num_features,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=transformer_dropout,
        )
        self.vae = TabularVAE(
            num_features=num_features,
            hidden_1=vae_hidden_1,
            hidden_2=vae_hidden_2,
            latent_dim=latent_dim,
            dropout=transformer_dropout,
        )
        self.fusion = GatedFusion(
            in_dim=d_model + latent_dim,
            num_features=num_features,
            fusion_dim=fusion_dim,
            dropout=fusion_dropout,
        )
        self.classifier = nn.Linear(fusion_dim, num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_t = self.transformer(x)
        z, x_hat, mu, logvar = self.vae(x)
        h_f = self.fusion(h_t, z, x)
        logits = self.classifier(h_f)
        return logits, x_hat, mu, logvar

    def predict_logits(self, x: torch.Tensor) -> torch.Tensor:
        logits, _, _, _ = self.forward(x)
        return logits


class ClassBalancedFocalLoss(nn.Module):
    """Class-Balanced Focal Loss using effective-number class weights (Page 12)."""

    def __init__(self, class_counts: list[int] | np.ndarray, gamma: float = 2.0, cb_beta: float = 0.9999):
        super().__init__()
        counts = np.maximum(np.asarray(class_counts, dtype=np.float64), 1.0)
        eff_num = 1.0 - np.power(cb_beta, counts)
        weights = (1.0 - cb_beta) / np.maximum(eff_num, 1e-8)
        weights = weights / weights.mean()
        weights = np.clip(weights, 0.5, 3.0)
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32))
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        alpha = self.weights[targets]
        return (alpha * torch.pow(1.0 - pt, self.gamma) * ce).mean()


def compute_vae_losses(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    l_recon = F.mse_loss(x_hat, x, reduction="mean")
    l_kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    return l_recon, l_kl


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Post-hoc temperature scaling optimizing validation NLL via L-BFGS (Eqs. 19-20)."""
    logits_t = torch.tensor(logits, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.long)
    base_nll = float(F.cross_entropy(logits_t, labels_t).item())

    log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def closure():
        optimizer.zero_grad()
        temp = torch.clamp(torch.exp(log_temp), min=0.05, max=10.0)
        loss = F.cross_entropy(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    best_t = float(torch.clamp(torch.exp(log_temp), min=0.05, max=10.0).item())
    opt_nll = float(F.cross_entropy(logits_t / best_t, labels_t).item())
    if not math.isfinite(opt_nll) or opt_nll > base_nll:
        return 1.0
    return round(best_t, 6)


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / float(temperature)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    e = np.exp(scaled)
    return e / e.sum(axis=1, keepdims=True)


def optimize_stage1_threshold(
    p_attack: np.ndarray,
    y_bin: np.ndarray,
    t_min: float = 0.70,
    t_max: float = 0.90,
    min_precision: float = 0.97,
) -> dict:
    """Select precision-first routing threshold tau_1 on validation probabilities (Table 9)."""
    grid = np.linspace(t_min, t_max, 81)
    best_constrained = None
    best_fallback = None

    for tau in grid:
        pred = (p_attack >= tau).astype(int)
        prec = float(precision_score(y_bin, pred, zero_division=0))
        rec = float(recall_score(y_bin, pred, zero_division=0))
        f1 = float(f1_score(y_bin, pred, zero_division=0))
        score = prec + f1
        row = {"tau": float(tau), "precision": prec, "recall": rec, "f1": f1, "score": score}
        if prec >= min_precision:
            if best_constrained is None or (rec, score) > (best_constrained["recall"], best_constrained["score"]):
                best_constrained = row
        if best_fallback is None or score > best_fallback["score"]:
            best_fallback = row

    chosen = best_constrained or best_fallback
    return {
        "threshold": round(chosen["tau"], 4),
        "val_precision": round(chosen["precision"], 4),
        "val_recall": round(chosen["recall"], 4),
        "val_f1": round(chosen["f1"], 4),
        "met_precision_target": best_constrained is not None,
    }


def predict_stage2_with_thresholds(probs: np.ndarray, thresholds: list[float] | np.ndarray) -> np.ndarray:
    """Apply OVR class thresholds with deterministic max-probability tie-breaking (Page 12)."""
    thr = np.asarray(thresholds, dtype=np.float32)[None, :]
    passed = probs >= thr
    argmax_all = np.argmax(probs, axis=1)
    masked_probs = np.where(passed, probs, -1.0)
    argmax_passed = np.argmax(masked_probs, axis=1)
    any_passed = passed.any(axis=1)
    return np.where(any_passed, argmax_passed, argmax_all)


def optimize_stage2_thresholds(
    probs: np.ndarray,
    y_attack: np.ndarray,
    num_classes: int,
    t_min: float = 0.10,
    t_max: float = 0.90,
) -> dict:
    """Optimize class-specific thresholds {tau_c} for multi-class Macro-F1 (Eq. 22, Table 9)."""
    grid = np.linspace(t_min, t_max, 41)
    thresholds = []
    for c in range(num_classes):
        y_c = (y_attack == c).astype(int)
        if y_c.sum() == 0:
            thresholds.append(0.5)
            continue
        p_c = probs[:, c]
        best_tau = 0.5
        best_f1 = -1.0
        for tau in grid:
            pred_c = (p_c >= tau).astype(int)
            f1 = float(f1_score(y_c, pred_c, zero_division=0))
            if f1 > best_f1:
                best_f1 = f1
                best_tau = float(tau)
        thresholds.append(best_tau)

    # Coordinate-descent refinement optimizing joint (0.5 * Macro-F1 + 0.5 * Accuracy)
    def _joint_score(preds: np.ndarray) -> float:
        mf1 = float(f1_score(y_attack, preds, average="macro", zero_division=0))
        acc = float((preds == y_attack).mean())
        return 0.5 * mf1 + 0.5 * acc

    cur = list(thresholds)
    best_joint = _joint_score(predict_stage2_with_thresholds(probs, cur))
    for _ in range(2):
        for c in range(num_classes):
            best_c_tau = cur[c]
            for tau in grid:
                cur[c] = float(tau)
                score = _joint_score(predict_stage2_with_thresholds(probs, cur))
                if score > best_joint + 1e-5:
                    best_joint = score
                    best_c_tau = float(tau)
            cur[c] = best_c_tau

    argmax_preds = np.argmax(probs, axis=1)
    argmax_f1 = float(f1_score(y_attack, argmax_preds, average="macro", zero_division=0))
    if best_joint <= _joint_score(argmax_preds):
        cur = [0.5] * num_classes
    thr_f1 = float(f1_score(y_attack, predict_stage2_with_thresholds(probs, cur), average="macro", zero_division=0))

    return {
        "thresholds": [round(t, 4) for t in cur],
        "val_argmax_macro_f1": round(argmax_f1, 4),
        "val_thresholded_macro_f1": round(thr_f1, 4),
    }


def export_numpy_weights(model: GenAIFusionClassifier, prefix: str) -> dict[str, np.ndarray]:
    """Export all inference weights as flat NumPy arrays matching src/predictor.py."""
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    out = {
        f"{prefix}tok_weight": sd["transformer.tokenizer.weight"],
        f"{prefix}tok_bias": sd["transformer.tokenizer.bias"],
        f"{prefix}final_norm_w": sd["transformer.final_norm.weight"],
        f"{prefix}final_norm_b": sd["transformer.final_norm.bias"],
        f"{prefix}pool_w": sd["transformer.pool.weight"],
        f"{prefix}pool_b": sd["transformer.pool.bias"],
        f"{prefix}vae_e1_w": sd["vae.enc1.weight"],
        f"{prefix}vae_e1_b": sd["vae.enc1.bias"],
        f"{prefix}vae_e1_nw": sd["vae.enc1_norm.weight"],
        f"{prefix}vae_e1_nb": sd["vae.enc1_norm.bias"],
        f"{prefix}vae_e2_w": sd["vae.enc2.weight"],
        f"{prefix}vae_e2_b": sd["vae.enc2.bias"],
        f"{prefix}vae_e2_nw": sd["vae.enc2_norm.weight"],
        f"{prefix}vae_e2_nb": sd["vae.enc2_norm.bias"],
        f"{prefix}vae_mu_w": sd["vae.fc_mu.weight"],
        f"{prefix}vae_mu_b": sd["vae.fc_mu.bias"],
        f"{prefix}gate_w": sd["fusion.gate.weight"],
        f"{prefix}gate_b": sd["fusion.gate.bias"],
        f"{prefix}f1_w": sd["fusion.fc1.weight"],
        f"{prefix}f1_b": sd["fusion.fc1.bias"],
        f"{prefix}f_nw": sd["fusion.f_norm.weight"],
        f"{prefix}f_nb": sd["fusion.f_norm.bias"],
        f"{prefix}f2_w": sd["fusion.fc2.weight"],
        f"{prefix}f2_b": sd["fusion.fc2.bias"],
        f"{prefix}skip_w": sd["fusion.input_skip.weight"],
        f"{prefix}skip_b": sd["fusion.input_skip.bias"],
        f"{prefix}cls_w": sd["classifier.weight"],
        f"{prefix}cls_b": sd["classifier.bias"],
    }
    for i in range(len(model.transformer.layers)):
        lp = f"transformer.layers.{i}."
        op = f"{prefix}l{i}_"
        for name in ("q_proj", "k_proj", "v_proj", "out_proj", "norm1", "linear1", "linear2", "norm2"):
            out[f"{op}{name}_w"] = sd[f"{lp}{name}.weight"]
            out[f"{op}{name}_b"] = sd[f"{lp}{name}.bias"]
    return out
