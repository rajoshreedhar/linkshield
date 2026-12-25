"""Safe, JSON-serialized probability calibration (Platt scaling & Isotonic regression).

Avoids unsafe pickle deserialization by persisting Platt logistic parameters or
Isotonic piecewise-linear thresholds in plain JSON.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from linkshield_ml.evaluation.metrics import (
    compute_classification_metrics,
    compute_ece,
    compute_reliability_bins,
)


def _logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


class ProbabilityCalibrator:
    """Serializable probability calibrator supporting Platt scaling and Isotonic regression."""

    def __init__(
        self,
        method: Literal["platt", "isotonic", "identity"],
        params: dict[str, Any],
    ) -> None:
        self.method = method
        self.params = params

    @classmethod
    def fit_platt(cls, y_prob: np.ndarray, y_true: np.ndarray) -> ProbabilityCalibrator:
        logits = _logit(y_prob).reshape(-1, 1)
        lr = LogisticRegression(C=1.0, solver="lbfgs")
        lr.fit(logits, np.asarray(y_true, dtype=np.int64))
        return cls(
            method="platt",
            params={
                "coef": float(lr.coef_[0][0]),
                "intercept": float(lr.intercept_[0]),
            },
        )

    @classmethod
    def fit_isotonic(cls, y_prob: np.ndarray, y_true: np.ndarray) -> ProbabilityCalibrator:
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0), np.asarray(y_true, dtype=np.float64))
        return cls(
            method="isotonic",
            params={
                "x_thresholds": [float(v) for v in iso.X_thresholds_],
                "y_thresholds": [float(v) for v in iso.y_thresholds_],
            },
        )

    def predict(self, y_prob: np.ndarray) -> np.ndarray:
        probs = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
        if self.method == "identity":
            return probs
        if self.method == "platt":
            z = self.params["coef"] * _logit(probs) + self.params["intercept"]
            z = np.clip(z, -50.0, 50.0)
            return 1.0 / (1.0 + np.exp(-z))
        if self.method == "isotonic":
            xs = np.asarray(self.params["x_thresholds"], dtype=np.float64)
            ys = np.asarray(self.params["y_thresholds"], dtype=np.float64)
            return np.clip(np.interp(probs, xs, ys), 0.0, 1.0)
        raise ValueError(f"Unsupported calibration method: {self.method}")

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"method": self.method, "params": self.params}
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> ProbabilityCalibrator:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(method=payload["method"], params=payload["params"])


def fit_and_select_calibrator(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    folds: list[Any] | None = None,
) -> tuple[ProbabilityCalibrator, np.ndarray, dict[str, Any]]:
    """Compare Platt scaling vs Isotonic regression using out-of-fold validation (no test leakage).

    If ``folds`` are provided, each calibration method is cross-validated on the group-disjoint
    folds to evaluate out-of-fold Brier score, log loss, and ECE before fitting the winning
    calibrator on all development OOF predictions.
    """
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.clip(np.asarray(oof_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    candidates: dict[str, np.ndarray] = {}
    if folds:
        for method in ("platt", "isotonic"):
            cv_cal_probs = np.zeros_like(p_arr)
            for fold in folds:
                if method == "platt":
                    cal = ProbabilityCalibrator.fit_platt(p_arr[fold.train_idx], y_arr[fold.train_idx])
                else:
                    cal = ProbabilityCalibrator.fit_isotonic(p_arr[fold.train_idx], y_arr[fold.train_idx])
                cv_cal_probs[fold.val_idx] = cal.predict(p_arr[fold.val_idx])
            candidates[method] = cv_cal_probs
    else:
        for method in ("platt", "isotonic"):
            cal = (
                ProbabilityCalibrator.fit_platt(p_arr, y_arr)
                if method == "platt"
                else ProbabilityCalibrator.fit_isotonic(p_arr, y_arr)
            )
            candidates[method] = cal.predict(p_arr)

    comparison: dict[str, Any] = {
        "uncalibrated": {
            "brier_score": compute_classification_metrics(y_arr, p_arr)["brier_score"],
            "log_loss": compute_classification_metrics(y_arr, p_arr)["log_loss"],
            "ece": compute_ece(y_arr, p_arr),
            "reliability_bins": compute_reliability_bins(y_arr, p_arr),
        }
    }

    for method, cal_probs in candidates.items():
        m = compute_classification_metrics(y_arr, cal_probs)
        comparison[method] = {
            "brier_score": m["brier_score"],
            "log_loss": m["log_loss"],
            "ece": m["ece"],
            "reliability_bins": compute_reliability_bins(y_arr, cal_probs),
        }

    # Select method with lowest Brier score (tie-break by log loss)
    best_method: Literal["platt", "isotonic"] = min(
        ("platt", "isotonic"),
        key=lambda m: (comparison[m]["brier_score"], comparison[m]["log_loss"]),
    )

    final_calibrator = (
        ProbabilityCalibrator.fit_platt(p_arr, y_arr)
        if best_method == "platt"
        else ProbabilityCalibrator.fit_isotonic(p_arr, y_arr)
    )

    report = {
        "selected_method": best_method,
        "comparison": comparison,
    }
    return final_calibrator, candidates[best_method], report
