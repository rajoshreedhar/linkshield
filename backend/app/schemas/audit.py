"""Pydantic v2 schemas for GET /audit-metrics matching Section 3.2 contract."""

from __future__ import annotations

from pydantic import BaseModel


class EvaluationResult(BaseModel):
    split_strategy: str
    pr_auc: float
    roc_auc: float
    fpr_at_tpr: dict[str, float]
    threshold: float


class GroupedEvaluationResult(EvaluationResult):
    group_column: str


class LeakageAudit(BaseModel):
    overlapping_entities: int
    random_split_overlap_count: int
    grouped_split_overlap_count: int
    interpretation: str


class TrainingMetadata(BaseModel):
    dataset_size: int
    unique_entities: int
    fold_count: int
    calibration_method: str


class AuditMetricsResponse(BaseModel):
    model_version: str
    evaluation_dataset: str
    grouping_column: str
    random_split: EvaluationResult
    grouped_split: GroupedEvaluationResult
    leakage_audit: LeakageAudit
    training_metadata: TrainingMetadata
