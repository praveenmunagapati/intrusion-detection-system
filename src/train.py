"""Stage 3: train the Two-Stage Generative-AI Fusion IDS, calibrate, optimize thresholds, log to MLflow.

Follows Ganesh et al. (2026) Algorithm 1 & Stage-1/Stage-2 pseudocode:
  1. Fit TabularFeaturizer strictly on training split.
  2. Run PSO/GA wrapper feature selection on train/val splits.
  3. Train Stage-1 (Normal vs Attack) with CB-Focal + beta*(L_Recon + L_KL) + early stopping on val macro-F1.
  4. Calibrate Stage-1 with L-BFGS Temperature Scaling (T1) and select precision-first tau_1.
  5. Train Stage-2 (Attack subtypes) on attack-only training data balanced via SMOTE + CB-Focal + VAE loss.
  6. Calibrate Stage-2 with L-BFGS Temperature Scaling (T2) and optimize OVR per-class thresholds {tau_c}.
  7. Save PyTorch checkpoints, NumPy inference weights (weights.npz), featurizer.json, and config.json.
"""
import json
import random
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import yaml
from imblearn.over_sampling import SMOTE
from sklearn.metrics import f1_score

from src.features import TabularFeaturizer, select_features
from src.mlflow_model import CloudIDSModel
from src.model import (
    ClassBalancedFocalLoss,
    GenAIFusionClassifier,
    compute_vae_losses,
    export_numpy_weights,
    fit_temperature,
    optimize_stage1_threshold,
    optimize_stage2_thresholds,
    softmax_np,
)
from src.tracking import setup_mlflow

MODEL_DIR = Path("models")


def _stratified_subset(x: np.ndarray, y: np.ndarray, max_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if max_samples <= 0 or len(x) <= max_samples:
        return x, y
    rng = np.random.default_rng(seed)
    idx = _epoch_indices(y, max_samples, rng)
    return x[idx], y[idx]


def _epoch_indices(y: np.ndarray, max_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Proportional stratified epoch sampling keeping minority classes well-represented."""
    n = len(y)
    if max_samples <= 0 or n <= max_samples:
        idx = np.arange(n)
        rng.shuffle(idx)
        return idx
    classes, counts = np.unique(y, return_counts=True)
    min_floor = min(300, max_samples // max(1, 2 * len(classes)))
    chosen = []
    for c, cnt in zip(classes, counts):
        c_idx = np.where(y == c)[0]
        prop = int(round(max_samples * (cnt / n)))
        take = min(int(cnt), max(min_floor, prop))
        if take >= cnt:
            chosen.append(c_idx)
        else:
            chosen.append(rng.choice(c_idx, size=take, replace=False))
    idx = np.concatenate(chosen)
    if len(idx) > max_samples:
        idx = rng.choice(idx, size=max_samples, replace=False)
    rng.shuffle(idx)
    return idx


def _batches(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    rng: np.random.Generator,
    max_epoch_samples: int = 0,
):
    idx = _epoch_indices(y, max_epoch_samples, rng) if shuffle else np.arange(len(x))
    for start in range(0, len(idx), batch_size):
        chunk = idx[start : start + batch_size]
        yield torch.from_numpy(x[chunk]), torch.from_numpy(y[chunk])


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def _collect_logits(model: GenAIFusionClassifier, x: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    outs = []
    for start in range(0, len(x), batch_size):
        xb = torch.from_numpy(x[start : start + batch_size]).to(device)
        outs.append(model.predict_logits(xb).detach().cpu().numpy())
    return np.vstack(outs)


def _train_stage(
    stage_name: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    num_classes: int,
    model_params: dict,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    focal_gamma: float,
    cb_beta: float,
    beta_kl_recon: float,
    max_epoch_samples: int,
    seed: int,
    device: torch.device | None = None,
) -> tuple[GenAIFusionClassifier, dict]:
    device = device or _get_device()
    non_blocking = device.type == "cuda"
    rng = np.random.default_rng(seed)
    counts = np.bincount(y_tr, minlength=num_classes)
    model = GenAIFusionClassifier(
        num_features=x_tr.shape[1],
        num_classes=num_classes,
        d_model=int(model_params["d_model"]),
        n_layers=int(model_params["n_layers"]),
        n_heads=int(model_params["n_heads"]),
        dim_feedforward=int(model_params["dim_feedforward"]),
        transformer_dropout=float(model_params["transformer_dropout"]),
        latent_dim=int(model_params["latent_dim"]),
        vae_hidden_1=int(model_params["vae_hidden_1"]),
        vae_hidden_2=int(model_params["vae_hidden_2"]),
        fusion_dim=int(model_params["fusion_dim"]),
        fusion_dropout=float(model_params["fusion_dropout"]),
    ).to(device)
    loss_fn = ClassBalancedFocalLoss(counts, gamma=focal_gamma, cb_beta=cb_beta).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.1)
    val_eval_cap = 0 if device.type == "cuda" else 10000
    x_va_eval, y_va_eval = _stratified_subset(x_va, y_va, val_eval_cap, seed + 7)

    best_score = -1.0
    best_f1 = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    patience_ctr = 0
    best_epoch = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        seen = 0
        for xb, yb in _batches(x_tr, y_tr, batch_size, True, rng, max_epoch_samples):
            xb = xb.to(device, non_blocking=non_blocking)
            yb = yb.to(device, non_blocking=non_blocking)
            optimizer.zero_grad()
            logits, x_hat, mu, logvar = model(xb)
            l_focal = loss_fn(logits, yb)
            l_recon, l_kl = compute_vae_losses(xb, x_hat, mu, logvar)
            loss = l_focal + beta_kl_recon * (l_recon + l_kl)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
            seen += len(xb)
        scheduler.step()

        val_logits = _collect_logits(model, x_va_eval)
        val_pred = np.argmax(val_logits, axis=1)
        val_f1 = float(f1_score(y_va_eval, val_pred, average="macro", zero_division=0))
        val_acc = float((val_pred == y_va_eval).mean())
        val_score = 0.5 * val_acc + 0.5 * val_f1
        avg_loss = total_loss / max(1, seen)
        mlflow.log_metrics(
            {f"{stage_name}_loss": avg_loss, f"{stage_name}_val_macro_f1": val_f1, f"{stage_name}_val_acc": val_acc},
            step=epoch,
        )
        print(
            f"[{stage_name}] epoch {epoch + 1}/{epochs}: "
            f"loss={avg_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}",
            flush=True,
        )

        if val_score > best_score:
            best_score = val_score
            best_f1 = val_f1
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(
                    f"[{stage_name}] early stopping at epoch {epoch + 1} "
                    f"(best epoch {best_epoch}, f1={best_f1:.4f})",
                    flush=True,
                )
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, {"best_epoch": best_epoch, "best_val_macro_f1": round(best_f1, 4)}


def _apply_attack_smote(
    x_atk: np.ndarray,
    y_atk: np.ndarray,
    num_classes: int,
    max_per_class: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    counts = np.bincount(y_atk, minlength=num_classes)
    eligible = [c for c, cnt in enumerate(counts) if cnt >= 2]
    if len(eligible) < 2:
        return x_atk, y_atk
    target = min(int(counts.max()), int(max_per_class))
    strategy = {c: target for c in eligible if counts[c] < target}
    if not strategy:
        return x_atk, y_atk
    min_cnt = min(int(counts[c]) for c in strategy)
    k_neighbors = min(5, min_cnt - 1)
    if k_neighbors < 1:
        return x_atk, y_atk
    smote = SMOTE(sampling_strategy=strategy, k_neighbors=k_neighbors, random_state=seed)
    x_res, y_res = smote.fit_resample(x_atk, y_atk)
    return x_res.astype(np.float32), y_res.astype(np.int64)


def main():
    params = yaml.safe_load(open("params.yaml"))
    fp = params["features"] if "features" in params else params["feature_selection"]
    mp = params["model"]
    tp = params["train"]
    cp = params["calibration"]

    seed = int(tp["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = _get_device()
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    dev_desc = f"{device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
    print(f"[train] using device={dev_desc}", flush=True)

    meta = json.load(open("data/prepared/meta.json"))
    train = pd.read_csv("data/prepared/train.csv")
    val = pd.read_csv("data/prepared/val.csv")
    normal_label = meta["normal_label"]
    all_labels = sorted(meta["labels"])
    attack_labels = [lab for lab in all_labels if lab != normal_label]
    ordered_labels = [normal_label] + attack_labels

    feat = TabularFeaturizer.fit(train, meta["numeric_cols"], meta["categorical_cols"])
    x_tr_all = feat.transform_all_df(train)
    x_va_all = feat.transform_all_df(val)

    lab2id = {lab: i for i, lab in enumerate(ordered_labels)}
    y_tr_multi = np.asarray([lab2id[y] for y in train["label"]], dtype=np.int64)
    y_va_multi = np.asarray([lab2id[y] for y in val["label"]], dtype=np.int64)

    setup_mlflow()
    with mlflow.start_run(run_name=f"two-stage-fusion-{meta['data_source']}-{fp['method']}") as run:
        t0 = time.time()
        fs_summary = select_features(feat, x_tr_all, y_tr_multi, x_va_all, y_va_multi, fp, seed=seed)
        print(
            f"[feature_selection] method={fs_summary['optimizer']} "
            f"selected={fs_summary['n_selected']}/{fs_summary['n_total']} "
            f"cost={fs_summary.get('best_cost', 0.0)}"
        )

        x_tr = x_tr_all[:, feat.selected_indices].astype(np.float32)
        x_va = x_va_all[:, feat.selected_indices].astype(np.float32)

        mlflow.log_params({
            "device": str(device),
            "data_source": meta["data_source"],
            "fs_method": fs_summary["optimizer"],
            "n_features_total": fs_summary["n_total"],
            "n_features_selected": fs_summary["n_selected"],
            **{f"model_{k}": v for k, v in mp.items()},
            **{f"train_{k}": v for k, v in tp.items()},
            **{f"cal_{k}": v for k, v in cp.items()},
        })

        # Stage-1: Binary Normal (0) vs Attack (1)
        y1_tr = (train["label"] != normal_label).to_numpy(dtype=np.int64)
        y1_va = (val["label"] != normal_label).to_numpy(dtype=np.int64)
        m1, s1_hist = _train_stage(
            stage_name="stage1",
            x_tr=x_tr,
            y_tr=y1_tr,
            x_va=x_va,
            y_va=y1_va,
            num_classes=2,
            model_params=mp,
            epochs=int(tp["epochs_stage1"]),
            batch_size=int(tp["batch_size"]),
            lr=float(tp["lr"]),
            weight_decay=float(tp["weight_decay"]),
            patience=int(tp["patience"]),
            focal_gamma=float(tp["focal_gamma_stage1"]),
            cb_beta=float(tp["cb_beta"]),
            beta_kl_recon=float(mp["beta_kl_recon"]),
            max_epoch_samples=int(tp.get("max_epoch_samples", 0)),
            seed=seed,
            device=device,
        )
        val_logits_1 = _collect_logits(m1, x_va)
        t1 = fit_temperature(val_logits_1, y1_va) if cp.get("temperature_scaling", True) else 1.0
        p1_va = softmax_np(val_logits_1, t1)
        s1_thr = optimize_stage1_threshold(
            p1_va[:, 1],
            y1_va,
            t_min=float(cp["stage1_threshold_min"]),
            t_max=float(cp["stage1_threshold_max"]),
            min_precision=float(cp["stage1_min_precision"]),
        )
        print(
            f"[stage1_cal] T1={t1} tau1={s1_thr['threshold']} "
            f"prec={s1_thr['val_precision']} rec={s1_thr['val_recall']}"
        )

        # Stage-2: Attack-only Multi-Class
        atk_lab2id = {lab: i for i, lab in enumerate(attack_labels)}
        tr_atk_mask = y1_tr == 1
        va_atk_mask = y1_va == 1
        x2_tr = x_tr[tr_atk_mask]
        y2_tr = np.asarray([atk_lab2id[y] for y in train.loc[tr_atk_mask, "label"]], dtype=np.int64)
        x2_va = x_va[va_atk_mask]
        y2_va = np.asarray([atk_lab2id[y] for y in val.loc[va_atk_mask, "label"]], dtype=np.int64)

        if tp.get("use_smote_stage2", True):
            n_before = len(x2_tr)
            x2_tr, y2_tr = _apply_attack_smote(
                x2_tr,
                y2_tr,
                num_classes=len(attack_labels),
                max_per_class=int(tp.get("smote_max_per_class", 12000)),
                seed=seed,
            )
            print(f"[stage2_smote] attack train rows: {n_before} -> {len(x2_tr)}")

        m2, s2_hist = _train_stage(
            stage_name="stage2",
            x_tr=x2_tr,
            y_tr=y2_tr,
            x_va=x2_va,
            y_va=y2_va,
            num_classes=len(attack_labels),
            model_params=mp,
            epochs=int(tp["epochs_stage2"]),
            batch_size=int(tp["batch_size"]),
            lr=float(tp["lr"]),
            weight_decay=float(tp["weight_decay"]),
            patience=int(tp["patience"]),
            focal_gamma=float(tp["focal_gamma_stage2"]),
            cb_beta=float(tp["cb_beta"]),
            beta_kl_recon=float(mp["beta_kl_recon"]),
            max_epoch_samples=int(tp.get("max_epoch_samples", 0)),
            seed=seed + 100,
            device=device,
        )
        val_logits_2 = _collect_logits(m2, x2_va)
        t2 = fit_temperature(val_logits_2, y2_va) if cp.get("temperature_scaling", True) else 1.0
        p2_va = softmax_np(val_logits_2, t2)
        s2_thr = optimize_stage2_thresholds(
            p2_va,
            y2_va,
            num_classes=len(attack_labels),
            t_min=float(cp["stage2_threshold_min"]),
            t_max=float(cp["stage2_threshold_max"]),
        )
        print(
            f"[stage2_cal] T2={t2} val_macro_f1: "
            f"argmax={s2_thr['val_argmax_macro_f1']} thr={s2_thr['val_thresholded_macro_f1']}"
        )

        train_seconds = time.time() - t0
        mlflow.log_metrics({
            "train_seconds": train_seconds,
            "T1": t1,
            "T2": t2,
            "tau_1": s1_thr["threshold"],
            "stage1_val_precision": s1_thr["val_precision"],
            "stage1_val_recall": s1_thr["val_recall"],
            "stage2_val_macro_f1": s2_thr["val_thresholded_macro_f1"],
        })

        MODEL_DIR.mkdir(exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in m1.state_dict().items()}, MODEL_DIR / "stage1.pt")
        torch.save({k: v.detach().cpu() for k, v in m2.state_dict().items()}, MODEL_DIR / "stage2.pt")
        weights = {**export_numpy_weights(m1, "s1_"), **export_numpy_weights(m2, "s2_")}
        np.savez(MODEL_DIR / "weights.npz", **weights)
        feat.save(MODEL_DIR / "featurizer.json")

        config = {
            "labels": ordered_labels,
            "normal_label": normal_label,
            "attack_labels": attack_labels,
            "num_features": feat.num_features,
            "selected_features": feat.selected_feature_names,
            "model_params": mp,
            "T1": t1,
            "T2": t2,
            "tau_1": s1_thr["threshold"],
            "tau_2": s2_thr["thresholds"],
            "stage1_summary": {**s1_hist, **s1_thr},
            "stage2_summary": {**s2_hist, **s2_thr},
            "feature_selection": fs_summary,
            "categorical_cols": meta["categorical_cols"],
            "numeric_cols": meta["numeric_cols"],
            "class_examples": meta.get("class_examples", {}),
            "data_source": meta["data_source"],
            "mlflow_run_id": run.info.run_id,
        }
        json.dump(config, open(MODEL_DIR / "config.json", "w"), indent=2)
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=CloudIDSModel(),
            artifacts={"model_dir": str(MODEL_DIR)},
            code_paths=["src"],
            pip_requirements=["numpy", "pandas"],
        )
        config["mlflow_model_uri"] = info.model_uri
        json.dump(config, open(MODEL_DIR / "config.json", "w"), indent=2)
        print(f"saved to {MODEL_DIR}/  (MLflow run {run.info.run_id}, model {info.model_uri}, {train_seconds:.1f}s)")


if __name__ == "__main__":
    main()
