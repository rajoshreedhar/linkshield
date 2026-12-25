"""Tests for GET /audit-metrics versioned report endpoint."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app


def test_audit_metrics_endpoint_returns_versioned_report() -> None:
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/audit-metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert data["model_version"] == "1.0.0"
        assert data["grouping_column"] == "effective_entity"
        assert data["random_split"]["split_strategy"] == "stratified_random"
        assert data["grouped_split"]["split_strategy"] == "stratified_group_kfold"
        assert data["grouped_split"]["group_column"] == "effective_entity"
        assert data["leakage_audit"]["grouped_split_overlap_count"] == 0
        assert data["leakage_audit"]["random_split_overlap_count"] > 0
        assert data["training_metadata"]["fold_count"] == 5
        assert data["training_metadata"]["dataset_size"] > 0
