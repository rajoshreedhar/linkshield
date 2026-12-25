"""Calibrated LightGBM + Character 1D-CNN ensemble weight selection and scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss


@dataclass(frozen=True)
class EnsembleConfig:
    """Versioned ensemble combination weight."""

    alpha: float  # Weight for LightGBM; (1 - alpha) for CNN


def combine_probabilities(
    p_lightgbm: np.ndarray | float,
    p_cnn: np.ndarray | float,
    alpha: float,
) -> np.ndarray:
    """Combine calibrated LightGBM and CNN probabilities linearly."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"Ensemble weight alpha must be in [0, 1], got {alpha}")
    p_lgb_arr = np.asarray(p_lightgbm, dtype=np.float64)
    p_cnn_arr = np.asarray(p_cnn, dtype=np.float64)
    return np.clip(alpha * p_lgb_arr + (1.0 - alpha) * p_cnn_arr, 0.0, 1.0)


def select_ensemble_alpha(
    p_lightgbm_oof: np.ndarray,
    p_cnn_oof: np.ndarray,
    y_true: np.ndarray,
    *,
    grid_steps: int = 21,
) -> tuple[float, dict[str, Any]]:
    """Select ensemble weight ``alpha`` on development OOF predictions minimizing log loss."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    alphas = np.linspace(0.0, 1.0, grid_steps)

    best_alpha = 0.5
    best_log_loss = float("inf")
    grid_results: list[dict[str, float]] = []

    for alpha in alphas:
        blended = combine_probabilities(p_lightgbm_oof, p_cnn_oof, float(alpha))
        clipped = np.clip(blended, 1e-7, 1.0 - 1e-7)
        ll = float(log_loss(y_arr, clipped, labels=[0, 1]))
        bs = float(brier_score_loss(y_arr, clipped))
        grid_results.append(
            {
                "alpha": round(float(alpha), 4),
                "log_loss": round(ll, 6),
                "brier_score": round(bs, 6),
            }
        )
        if ll < best_log_loss:
            best_log_loss = ll
            best_alpha = float(alpha)

    return round(best_alpha, 4), {
        "selected_alpha": round(best_alpha, 4),
        "best_oof_log_loss": round(best_log_loss, 6),
        "grid_search": grid_results,
    }
