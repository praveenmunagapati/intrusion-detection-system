"""Evaluation metrics matching Ganesh et al. (2026) Eqs. (23)-(29) and Table 3 / 10."""
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def multiclass_brier_score(probs: np.ndarray, y_true_idx: np.ndarray) -> float:
    """Multi-class Brier score per Eq. (29): mean_i sum_c (p_{i,c} - y_{i,c})^2."""
    n, c = probs.shape
    y_oh = np.zeros((n, c), dtype=np.float64)
    y_oh[np.arange(n), y_true_idx] = 1.0
    return float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))


def expected_calibration_error(probs: np.ndarray, y_true_idx: np.ndarray, n_bins: int = 15) -> float:
    """Top-label Expected Calibration Error (ECE)."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true_idx).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_idx)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def compute_all_metrics(
    y_true_labels: list[str] | np.ndarray,
    y_pred_labels: list[str] | np.ndarray,
    probs: np.ndarray,
    labels: list[str],
    normal_label: str = "Normal",
) -> dict:
    lab2id = {lab: i for i, lab in enumerate(labels)}
    y_true_idx = np.asarray([lab2id[y] for y in y_true_labels], dtype=np.int64)
    y_pred_idx = np.asarray([lab2id[y] for y in y_pred_labels], dtype=np.int64)

    metrics = {
        "accuracy": float(accuracy_score(y_true_idx, y_pred_idx)),
        "macro_precision": float(precision_score(y_true_idx, y_pred_idx, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true_idx, y_pred_idx, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true_idx, y_pred_idx, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true_idx, y_pred_idx, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true_idx, y_pred_idx)),
        "kappa": float(cohen_kappa_score(y_true_idx, y_pred_idx)),
        "brier_score": multiclass_brier_score(probs, y_true_idx),
        "ece": expected_calibration_error(probs, y_true_idx),
    }

    present = np.unique(y_true_idx)
    if len(present) >= 2:
        try:
            y_bin = label_binarize(y_true_idx, classes=list(range(len(labels))))
            metrics["auc_roc"] = float(
                roc_auc_score(y_bin[:, present], probs[:, present], average="macro", multi_class="ovr")
            )
            metrics["auc_pr"] = float(average_precision_score(y_bin[:, present], probs[:, present], average="macro"))
        except ValueError:
            pass

    if normal_label in lab2id:
        y_bin_true = (np.asarray(y_true_labels) != normal_label).astype(int)
        y_bin_pred = (np.asarray(y_pred_labels) != normal_label).astype(int)
        tn = int(((y_bin_true == 0) & (y_bin_pred == 0)).sum())
        fp = int(((y_bin_true == 0) & (y_bin_pred == 1)).sum())
        fn = int(((y_bin_true == 1) & (y_bin_pred == 0)).sum())
        tp = int(((y_bin_true == 1) & (y_bin_pred == 1)).sum())
        metrics["stage1_precision"] = float(tp / max(1, tp + fp))
        metrics["stage1_recall"] = float(tp / max(1, tp + fn))
        metrics["stage1_fpr"] = float(fp / max(1, fp + tn))
        metrics["stage1_fnr"] = float(fn / max(1, fn + tp))
    return metrics
