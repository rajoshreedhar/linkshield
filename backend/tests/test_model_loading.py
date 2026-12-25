"""Tests for startup-only artifact loading, SHA-256 verification, and failure modes."""

from __future__ import annotations

from pathlib import Path
import shutil

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.core.model_loader import load_model_bundle
from app.main import create_app


def test_load_model_bundle_succeeds() -> None:
    settings = Settings()
    bundle = load_model_bundle(settings.model_artifact_dir)
    assert bundle.model_version == "1.0.0"
    assert bundle.feature_version == "1.0.0"
    assert bundle.onnx_session is not None
    assert bundle.lightgbm_booster is not None
    assert bundle.tree_explainer is not None


def test_missing_manifest_fails_startup(tmp_path: Path) -> None:
    bad_settings = Settings(model_artifact_dir=tmp_path)
    app = create_app(settings=bad_settings)
    with pytest.raises(FileNotFoundError):
        with TestClient(app):
            pass


def test_corrupted_artifact_checksum_fails_startup(tmp_path: Path) -> None:
    src_dir = Settings().model_artifact_dir
    dst_dir = tmp_path / "artifacts"
    shutil.copytree(src_dir, dst_dir)
    # Tamper with thresholds artifact after manifest was computed
    (dst_dir / "thresholds" / "production.json").write_text('{"tampered": true}', encoding="utf-8")

    with pytest.raises(ValueError, match="Checksum mismatch"):
        load_model_bundle(dst_dir)


def test_health_endpoint_reports_healthy_and_unhealthy() -> None:
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "healthy"
        assert body["model_loaded"] is True
        assert body["model_version"] == "1.0.0"

        # Simulate unavailable bundle -> 503 unhealthy
        app.state.model_bundle = None
        unhealthy = client.get("/health")
        assert unhealthy.status_code == 503
        assert unhealthy.json()["model_loaded"] is False
