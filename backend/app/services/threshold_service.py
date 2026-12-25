"""Thresholding service delegating to canonical LinkShield verdict rules."""

from __future__ import annotations

from typing import Literal

from linkshield_ml.models.thresholds import classify_probability

from app.core.model_loader import ModelBundle

Verdict = Literal["Safe", "Suspicious", "High Risk"]


def evaluate_verdict(ensemble_probability: float, bundle: ModelBundle) -> tuple[Verdict, float, float]:
    """Return ``(verdict, suspicious_threshold, high_risk_threshold)``."""
    t_susp = float(bundle.thresholds["suspicious"])
    t_high = float(bundle.thresholds["high_risk"])
    verdict = classify_probability(ensemble_probability, t_susp, t_high)
    return verdict, t_susp, t_high
