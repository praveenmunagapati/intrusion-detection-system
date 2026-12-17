"""Pure NumPy inference for the Two-Stage Generative-AI Fusion IDS.

Training uses PyTorch (src/model.py); serving uses pure NumPy + JSON (no PyTorch or
scikit-learn required in the serving Docker image), keeping RAM well under Render's
512 MB free-tier limit while matching PyTorch probabilities within 1e-5.
"""
import json
from pathlib import Path

import numpy as np

from src.features import TabularFeaturizer


def _gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x * x * x))))


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - x.max(axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=axis, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


class Predictor:
    def __init__(self, model_dir: str | Path = "models"):
        d = Path(model_dir)
        self.config = json.load(open(d / "config.json"))
        self.labels = self.config["labels"]
        self.normal_label = self.config["normal_label"]
        self.attack_labels = self.config["attack_labels"]
        self.model_params = self.config["model_params"]
        self.t1 = float(self.config["T1"])
        self.t2 = float(self.config["T2"])
        self.tau1 = float(self.config["tau_1"])
        self.tau2 = np.asarray(self.config["tau_2"], dtype=np.float32)
        self.feat = TabularFeaturizer.load(d / "featurizer.json")
        self.w = dict(np.load(d / "weights.npz"))

    def _forward_stage(self, x_sel: np.ndarray, prefix: str) -> np.ndarray:
        w = self.w
        mp = self.model_params
        n_layers = int(mp["n_layers"])
        n_heads = int(mp["n_heads"])
        d_model = int(mp["d_model"])
        d_head = d_model // n_heads
        b, seq = x_sel.shape

        # Feature-Token Transformer (Eq. 7)
        tok = x_sel[:, :, None] * w[f"{prefix}tok_weight"][None, :, :] + w[f"{prefix}tok_bias"][None, :, :]
        for i in range(n_layers):
            op = f"{prefix}l{i}_"
            q = (tok @ w[f"{op}q_proj_w"].T + w[f"{op}q_proj_b"]).reshape(b, seq, n_heads, d_head).transpose(0, 2, 1, 3)
            k = (tok @ w[f"{op}k_proj_w"].T + w[f"{op}k_proj_b"]).reshape(b, seq, n_heads, d_head).transpose(0, 2, 1, 3)
            v = (tok @ w[f"{op}v_proj_w"].T + w[f"{op}v_proj_b"]).reshape(b, seq, n_heads, d_head).transpose(0, 2, 1, 3)
            scores = np.matmul(q, k.transpose(0, 1, 3, 2)) / np.sqrt(d_head)
            attn = _softmax(scores, axis=-1)
            ctx = np.matmul(attn, v).transpose(0, 2, 1, 3).reshape(b, seq, d_model)
            tok = _layer_norm(
                tok + (ctx @ w[f"{op}out_proj_w"].T + w[f"{op}out_proj_b"]),
                w[f"{op}norm1_w"],
                w[f"{op}norm1_b"],
            )
            ffn_h = _gelu_tanh(tok @ w[f"{op}linear1_w"].T + w[f"{op}linear1_b"])
            ffn = ffn_h @ w[f"{op}linear2_w"].T + w[f"{op}linear2_b"]
            tok = _layer_norm(tok + ffn, w[f"{op}norm2_w"], w[f"{op}norm2_b"])

        tok = _layer_norm(tok, w[f"{prefix}final_norm_w"], w[f"{prefix}final_norm_b"])
        attn_pool = _softmax(tok @ w[f"{prefix}pool_w"].T + w[f"{prefix}pool_b"], axis=1)
        h_t = (attn_pool * tok).sum(axis=1)

        # VAE deterministic latent representation (mu)
        h = _gelu_tanh(_layer_norm(x_sel @ w[f"{prefix}vae_e1_w"].T + w[f"{prefix}vae_e1_b"],
                                   w[f"{prefix}vae_e1_nw"], w[f"{prefix}vae_e1_nb"]))
        h = _gelu_tanh(_layer_norm(h @ w[f"{prefix}vae_e2_w"].T + w[f"{prefix}vae_e2_b"],
                                   w[f"{prefix}vae_e2_nw"], w[f"{prefix}vae_e2_nb"]))
        z = h @ w[f"{prefix}vae_mu_w"].T + w[f"{prefix}vae_mu_b"]

        # Sigmoid Gated Fusion + residual tabular skip (Eq. 11)
        cat = np.concatenate([h_t, z], axis=-1)
        g = _sigmoid(cat @ w[f"{prefix}gate_w"].T + w[f"{prefix}gate_b"])
        f_h = _gelu_tanh(_layer_norm(cat @ w[f"{prefix}f1_w"].T + w[f"{prefix}f1_b"],
                                     w[f"{prefix}f_nw"], w[f"{prefix}f_nb"]))
        f = f_h @ w[f"{prefix}f2_w"].T + w[f"{prefix}f2_b"]
        h_f = g * f + (x_sel @ w[f"{prefix}skip_w"].T + w[f"{prefix}skip_b"])
        return h_f @ w[f"{prefix}cls_w"].T + w[f"{prefix}cls_b"]

    def _transform_inputs(self, inputs) -> np.ndarray:
        if isinstance(inputs, np.ndarray):
            return inputs.astype(np.float32)
        if hasattr(inputs, "columns"):
            return self.feat.transform_df(inputs)
        return self.feat.transform_records(inputs)

    def predict_batch(self, inputs, batch_size: int = 1024) -> dict:
        x_sel = self._transform_inputs(inputs)
        n = len(x_sel)
        if n == 0:
            return {
                "probs": np.zeros((0, len(self.labels)), dtype=np.float32),
                "p1_attack": np.zeros(0, dtype=np.float32),
                "is_attack": np.zeros(0, dtype=bool),
                "predicted_labels": [],
            }

        p1_list = []
        p2_list = []
        for i in range(0, n, batch_size):
            xb = x_sel[i : i + batch_size]
            logits_1 = self._forward_stage(xb, "s1_")
            logits_2 = self._forward_stage(xb, "s2_")
            p1_list.append(_softmax(logits_1 / self.t1, axis=-1))
            p2_list.append(_softmax(logits_2 / self.t2, axis=-1))

        p1 = np.vstack(p1_list)
        p2 = np.vstack(p2_list)

        # Compose full calibrated probability distribution over [Normal, *attack_labels]
        probs = np.empty((n, 1 + len(self.attack_labels)), dtype=np.float32)
        probs[:, 0] = p1[:, 0]
        probs[:, 1:] = p1[:, 1:2] * p2

        # Stage-1 routing decision (Eq. 14) + Stage-2 OVR threshold tie-break (Eq. 16 & Page 12)
        is_attack = p1[:, 1] >= self.tau1
        passed = p2 >= self.tau2[None, :]
        argmax_all = np.argmax(p2, axis=1)
        masked = np.where(passed, p2, -1.0)
        argmax_passed = np.argmax(masked, axis=1)
        s2_idx = np.where(passed.any(axis=1), argmax_passed, argmax_all)

        predicted_labels = [
            self.attack_labels[int(s2_idx[i])] if is_attack[i] else self.normal_label
            for i in range(n)
        ]
        return {
            "probs": probs,
            "p1_attack": p1[:, 1],
            "is_attack": is_attack,
            "p2_probs": p2,
            "predicted_labels": predicted_labels,
        }

    def predict_proba(self, inputs, batch_size: int = 1024) -> np.ndarray:
        return self.predict_batch(inputs, batch_size=batch_size)["probs"]

    def predict(self, record: dict, k: int = 3) -> dict:
        out = self.predict_batch([record])
        probs = out["probs"][0]
        pred_label = out["predicted_labels"][0]
        is_attack = bool(out["is_attack"][0])
        attack_prob = float(out["p1_attack"][0])
        pred_idx = self.labels.index(pred_label)
        top = np.argsort(-probs)[: min(k, len(self.labels))]
        ranked = [{"label": self.labels[int(i)], "score": round(float(probs[int(i)]), 4)} for i in top]
        return {
            "prediction": pred_label,
            "is_attack": is_attack,
            "attack_probability": round(attack_prob, 4),
            "confidence": round(float(probs[pred_idx]), 4),
            "routed_to_stage2": is_attack,
            "top_k": ranked,
        }
