"""Classification, low-FPR operating point, and calibration metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_fpr_at_tpr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_tprs: tuple[float, ...] = (0.90, 0.95, 0.99),
) -> dict[str, float]:
    """Compute the minimum false-positive rate achieved at each target true-positive rate."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    results: dict[str, float] = {}
    for target in target_tprs:
        idx = np.where(tpr >= target)[0]
        value = float(fpr[idx[0]]) if len(idx) > 0 else 1.0
        results[f"{target:.2f}"] = round(value, 6)
    return results


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over uniform probability bins."""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_arr)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob_arr >= low) & (y_prob_arr <= high)
        else:
            mask = (y_prob_arr >= low) & (y_prob_arr < high)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(y_prob_arr[mask].mean())
            avg_acc = float(y_true_arr[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
    return round(float(ece), 6)


def compute_reliability_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, float | int]]:
    """Compute reliability diagram bin statistics."""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, float | int]] = []
    for i in range(n_bins):
        low, high = float(bin_edges[i]), float(bin_edges[i + 1])
        mask = (y_prob_arr >= low) & (y_prob_arr <= high if i == n_bins - 1 else y_prob_arr < high)
        count = int(mask.sum())
        bins.append(
            {
                "bin_lower": round(low, 4),
                "bin_upper": round(high, 4),
                "count": count,
                "mean_predicted": round(float(y_prob_arr[mask].mean()), 6) if count > 0 else 0.0,
                "empirical_positive_rate": round(float(y_true_arr[mask].mean()), 6) if count > 0 else 0.0,
            }
        )
    return bins


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute the full required LinkShield evaluation metric suite."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y_pred = (y_prob_arr >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    fpr_val = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "pr_auc": round(float(average_precision_score(y_true_arr, y_prob_arr)), 6),
        "roc_auc": round(float(roc_auc_score(y_true_arr, y_prob_arr)), 6),
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 6),
        "fpr": round(fpr_val, 6),
        "fpr_at_tpr": compute_fpr_at_tpr(y_true_arr, y_prob_arr),
        "brier_score": round(float(brier_score_loss(y_true_arr, y_prob_arr)), 6),
        "log_loss": round(float(log_loss(y_true_arr, y_prob_arr, labels=[0, 1])), 6),
        "ece": compute_ece(y_true_arr, y_prob_arr),
        "threshold": round(float(threshold), 6),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }
