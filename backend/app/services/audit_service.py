"""Versioned audit-metrics service serving precomputed evaluation reports."""

from __future__ import annotations

from app.core.model_loader import ModelBundle
from app.schemas.audit import (
    AuditMetricsResponse,
    EvaluationResult,
    GroupedEvaluationResult,
    LeakageAudit,
    TrainingMetadata,
)


def get_audit_metrics(bundle: ModelBundle) -> AuditMetricsResponse:
    """Return the validated versioned audit metrics loaded at startup."""
    raw = bundle.audit_report
    return AuditMetricsResponse(
        model_version=str(raw["model_version"]),
        evaluation_dataset=str(raw["evaluation_dataset"]),
        grouping_column=str(raw["grouping_column"]),
        random_split=EvaluationResult(**raw["random_split"]),
        grouped_split=GroupedEvaluationResult(**raw["grouped_split"]),
        leakage_audit=LeakageAudit(
            overlapping_entities=int(raw["leakage_audit"]["overlapping_entities"]),
            random_split_overlap_count=int(raw["leakage_audit"]["random_split_overlap_count"]),
            grouped_split_overlap_count=int(raw["leakage_audit"]["grouped_split_overlap_count"]),
            interpretation=str(raw["leakage_audit"]["interpretation"]),
        ),
        training_metadata=TrainingMetadata(**raw["training_metadata"]),
    )
