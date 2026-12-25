"""Unit tests for JSON-serialized probability calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from linkshield_ml.models.calibration import (
    ProbabilityCalibrator,
    fit_and_select_calibrator,
)


def test_platt_and_isotonic_roundtrip_json(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    y = np.array([0] * 150 + [1] * 150)
    raw = np.clip(np.where(y == 1, rng.normal(0.8, 0.15, 300), rng.normal(0.2, 0.15, 300)), 0.01, 0.99)

    for cal in (
        ProbabilityCalibrator.fit_platt(raw, y),
        ProbabilityCalibrator.fit_isotonic(raw, y),
    ):
        save_path = tmp_path / f"{cal.method}.json"
        cal.save(save_path)
        reloaded = ProbabilityCalibrator.load(save_path)

        p1 = cal.predict(raw)
        p2 = reloaded.predict(raw)
        assert np.allclose(p1, p2, atol=1e-7)
        assert np.all((p1 >= 0.0) & (p1 <= 1.0))


def test_fit_and_select_calibrator_returns_valid_report() -> None:
    rng = np.random.default_rng(7)
    y = np.array([0] * 100 + [1] * 100)
    raw = np.clip(np.where(y == 1, rng.normal(0.78, 0.14, 200), rng.normal(0.22, 0.14, 200)), 0.01, 0.99)

    cal, oof_cal, report = fit_and_select_calibrator(raw, y)
    assert cal.method in {"platt", "isotonic"}
    assert report["selected_method"] == cal.method
    assert oof_cal.shape == raw.shape
    assert "brier_score" in report["comparison"][cal.method]
    assert "ece" in report["comparison"][cal.method]
