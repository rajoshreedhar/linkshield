"""Low-FPR threshold selection and canonical verdict classification."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from sklearn.metrics import roc_curve

Verdict = Literal["Safe", "Suspicious", "High Risk"]


@dataclass(frozen=True)
class ThresholdConfig:
    """Validated operating thresholds."""

    suspicious: float
    high_risk: float


def classify_probability(
    probability: float,
    suspicious_threshold: float,
    high_risk_threshold: float,
) -> Verdict:
    """Map calibrated ensemble probability to canonical LinkShield verdict."""
    if probability < suspicious_threshold:
        return "Safe"
    if probability < high_risk_threshold:
        return "Suspicious"
    return "High Risk"


def _select_threshold_for_max_fpr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_fpr: float,
) -> tuple[float, float, float, bool]:
    """Find the lowest threshold achieving FPR <= max_fpr (maximizing recall within budget)."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    valid = np.where((fpr <= max_fpr) & np.isfinite(thresholds))[0]
    if len(valid) == 0:
        # No finite threshold meets the budget; return highest threshold and flag limitation
        finite = np.where(np.isfinite(thresholds))[0]
        idx = int(finite[0]) if len(finite) > 0 else 0
        return float(np.clip(thresholds[idx], 0.0, 1.0)), float(fpr[idx]), float(tpr[idx]), False

    # Among thresholds within max_fpr, choose the one with highest TPR (last valid index)
    best_idx = int(valid[-1])
    thr = float(np.clip(thresholds[best_idx], 0.01, 0.99))
    return thr, float(fpr[best_idx]), float(tpr[best_idx]), True


def select_low_fpr_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    suspicious_max_fpr: float = 0.05,
    high_risk_max_fpr: float = 0.01,
    min_recall_objective: float = 0.80,
) -> dict[str, Any]:
    """Select ``T_suspicious`` and ``T_high_risk`` on validation predictions only."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)

    t_susp, susp_fpr, susp_tpr, susp_met = _select_threshold_for_max_fpr(
        y_arr, p_arr, max_fpr=suspicious_max_fpr
    )
    t_high, high_fpr, high_tpr, high_met = _select_threshold_for_max_fpr(
        y_arr, p_arr, max_fpr=high_risk_max_fpr
    )

    limitations: list[str] = []
    if not susp_met:
        limitations.append(
            f"No validation threshold satisfied suspicious_max_fpr <= {suspicious_max_fpr:.3f}."
        )
    if not high_met:
        limitations.append(
            f"No validation threshold satisfied high_risk_max_fpr <= {high_risk_max_fpr:.3f}."
        )
    if susp_tpr < min_recall_objective:
        limitations.append(
            f"Suspicious threshold recall ({susp_tpr:.4f}) is below target recall objective ({min_recall_objective:.2f})."
        )

    # Guarantee strict ordering T_suspicious < T_high_risk
    if t_high <= t_susp:
        t_high = min(0.99, round(t_susp + 0.05, 4))
        limitations.append(
            "High-risk threshold coincided with suspicious threshold; separated by +0.05 margin."
        )

    return {
        "suspicious": round(t_susp, 4),
        "high_risk": round(t_high, 4),
        "policy": {
            "suspicious_max_fpr": suspicious_max_fpr,
            "high_risk_max_fpr": high_risk_max_fpr,
            "min_recall_objective": min_recall_objective,
        },
        "validation_operating_points": {
            "suspicious": {
                "fpr": round(susp_fpr, 6),
                "tpr": round(susp_tpr, 6),
                "budget_met": susp_met,
            },
            "high_risk": {
                "fpr": round(high_fpr, 6),
                "tpr": round(high_tpr, 6),
                "budget_met": high_met,
            },
        },
        "limitations": limitations,
    }


def save_thresholds(payload: dict[str, Any], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def load_thresholds(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
