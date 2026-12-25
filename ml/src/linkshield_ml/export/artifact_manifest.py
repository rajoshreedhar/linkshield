"""Artifact manifest builder and SHA-256 checksum verifier."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
from typing import Any


def compute_sha256(file_path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with Path(file_path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _safe_pkg_version(pkg_name: str) -> str:
    try:
        return importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def build_artifact_manifest(
    artifacts_root: str | Path,
    *,
    model_version: str,
    feature_version: str,
    dataset_version: str,
    ensemble_weight: float,
    sequence_length: int,
    seed: int,
    validation_strategy: str = "stratified_group_kfold",
    training_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble and persist ``manifest.json`` with SHA-256 checksums for all required artifacts."""
    root = Path(artifacts_root)
    artifact_paths = {
        "lightgbm_model": "lightgbm/model.txt",
        "cnn_model": "cnn/linkshield_cnn.onnx",
        "lightgbm_calibration": "calibration/lightgbm.json",
        "cnn_calibration": "calibration/cnn.json",
        "calibration": "calibration/ensemble.json",
        "thresholds": "thresholds/production.json",
        "feature_schema": "feature_schema.json",
        "character_vocabulary": "cnn/vocabulary.json",
        "audit_report": "audit_metrics.json",
    }

    checksums: dict[str, str] = {}
    for key, rel_path in artifact_paths.items():
        full_path = root / rel_path
        if not full_path.exists():
            raise FileNotFoundError(f"Required artifact missing for manifest ({key}): {full_path}")
        checksums[rel_path] = compute_sha256(full_path)

    manifest = {
        "model_version": model_version,
        "feature_version": feature_version,
        "dataset_version": dataset_version,
        "seed": int(seed),
        "validation_strategy": validation_strategy,
        "grouping_column": "effective_entity",
        "lightgbm_model": artifact_paths["lightgbm_model"],
        "cnn_model": artifact_paths["cnn_model"],
        "lightgbm_calibration": artifact_paths["lightgbm_calibration"],
        "cnn_calibration": artifact_paths["cnn_calibration"],
        "calibration": artifact_paths["calibration"],
        "ensemble_weight": round(float(ensemble_weight), 4),
        "thresholds": artifact_paths["thresholds"],
        "feature_schema": artifact_paths["feature_schema"],
        "character_vocabulary": artifact_paths["character_vocabulary"],
        "audit_report": artifact_paths["audit_report"],
        "sequence_length": int(sequence_length),
        "checksums": checksums,
        "training_config": training_config or {},
        "dependency_versions": {
            "lightgbm": _safe_pkg_version("lightgbm"),
            "torch": _safe_pkg_version("torch"),
            "onnx": _safe_pkg_version("onnx"),
            "onnxruntime": _safe_pkg_version("onnxruntime"),
            "scikit-learn": _safe_pkg_version("scikit-learn"),
            "tldextract": _safe_pkg_version("tldextract"),
            "numpy": _safe_pkg_version("numpy"),
            "pandas": _safe_pkg_version("pandas"),
        },
    }

    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_artifact_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Validate that every file referenced in ``manifest.json`` exists and matches its SHA-256."""
    m_path = Path(manifest_path)
    if not m_path.exists():
        raise FileNotFoundError(f"Artifact manifest not found: {m_path}")

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    root = m_path.parent
    checksums: dict[str, str] = manifest.get("checksums", {})
    if not checksums:
        raise ValueError("Manifest contains no artifact checksums.")

    for rel_path, expected_hash in checksums.items():
        target = root / rel_path
        if not target.exists():
            raise FileNotFoundError(f"Manifest artifact missing: {target}")
        actual_hash = compute_sha256(target)
        if actual_hash != expected_hash:
            raise ValueError(
                f"Checksum mismatch for {rel_path}: expected {expected_hash}, got {actual_hash}"
            )

    return manifest
