"""Calibrated LightGBM + ONNX Runtime CharCNN ensemble scoring service."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from linkshield_ml.models.ensemble import combine_probabilities
from linkshield_ml.models.lightgbm_model import predict_lightgbm

from app.core.model_loader import ModelBundle

ConfidenceLabel = Literal["Low", "Moderate", "High"]


@dataclass(frozen=True)
class EnsembleOutput:
    """Calibrated component and ensemble probabilities plus model confidence."""

    lightgbm_prob: float
    cnn_prob: float
    ensemble_prob: float
    confidence_label: ConfidenceLabel


def compute_confidence_label(
    lightgbm_prob: float,
    cnn_prob: float,
    ensemble_prob: float,
    suspicious_threshold: float,
    high_risk_threshold: float,
) -> ConfidenceLabel:
    """Compute model confidence from inter-model agreement and boundary margin.

    Note: ``confidence_label`` describes model agreement and decision certainty, NOT
    risk severity. A Safe URL with strong agreement between both models has High confidence.
    """
    disagreement = abs(lightgbm_prob - cnn_prob)
    nearest_boundary = min(
        abs(ensemble_prob - suspicious_threshold),
        abs(ensemble_prob - high_risk_threshold),
    )

    if disagreement <= 0.15 and nearest_boundary >= 0.10:
        return "High"
    if disagreement <= 0.35 and nearest_boundary >= 0.03:
        return "Moderate"
    return "Low"


def score_ensemble(
    feature_df: pd.DataFrame,
    token_ids: np.ndarray,
    bundle: ModelBundle,
) -> EnsembleOutput:
    """Run LightGBM and ONNX CNN inference, apply calibration, and combine."""
    raw_lgb = float(predict_lightgbm(bundle.lightgbm_booster, feature_df)[0])
    cal_lgb = float(bundle.lgb_calibrator.predict(np.array([raw_lgb]))[0])

    ort_out = bundle.onnx_session.run(
        None,
        {bundle.onnx_input_name: np.asarray(token_ids, dtype=np.int64)},
    )
    raw_cnn = float(np.asarray(ort_out[0], dtype=np.float64).reshape(-1)[0])
    cal_cnn = float(bundle.cnn_calibrator.predict(np.array([raw_cnn]))[0])

    blended = float(combine_probabilities(cal_lgb, cal_cnn, bundle.ensemble_weight))
    final_ens = float(bundle.ensemble_calibrator.predict(np.array([blended]))[0])

    cal_lgb = round(min(max(cal_lgb, 0.0), 1.0), 6)
    cal_cnn = round(min(max(cal_cnn, 0.0), 1.0), 6)
    final_ens = round(min(max(final_ens, 0.0), 1.0), 6)

    confidence = compute_confidence_label(
        cal_lgb,
        cal_cnn,
        final_ens,
        suspicious_threshold=float(bundle.thresholds["suspicious"]),
        high_risk_threshold=float(bundle.thresholds["high_risk"]),
    )

    return EnsembleOutput(
        lightgbm_prob=cal_lgb,
        cnn_prob=cal_cnn,
        ensemble_prob=final_ens,
        confidence_label=confidence,
    )
