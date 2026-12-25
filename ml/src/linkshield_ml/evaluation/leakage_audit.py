"""Leakage benchmark comparing stratified random splits against entity-grouped splits."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from linkshield_ml.datasets.grouping import summarize_entity_groups
from linkshield_ml.evaluation.grouped_cv import get_grouped_cv_splits
from linkshield_ml.evaluation.metrics import compute_classification_metrics
from linkshield_ml.evaluation.random_split import get_random_cv_splits
from linkshield_ml.models.lightgbm_model import _sanitize_lgb_params


def run_leakage_audit(
    df: pd.DataFrame,
    X: pd.DataFrame,
    lgb_params: dict[str, Any],
    *,
    n_splits: int = 5,
    random_state: int = 42,
    threshold: float = 0.5,
    model_version: str = "1.0.0",
    evaluation_dataset: str = "linkshield-synthetic-v1",
    calibration_method: str = "isotonic",
) -> dict[str, Any]:
    """Compare stratified random CV vs StratifiedGroupKFold on ``effective_entity``.

    Produces the exact schema expected by ``GET /audit-metrics`` plus extended fold details.
    Random-split metrics are strictly for leakage demonstration, never final production claims.
    """
    y = df["label"].to_numpy(dtype=np.int64)
    entities = df["effective_entity"].astype(str).to_numpy()
    params = _sanitize_lgb_params(lgb_params)

    # 1. Stratified Random CV (deliberately ignores effective_entity to demonstrate leakage)
    random_splits = get_random_cv_splits(df, n_splits=n_splits, random_state=random_state)
    random_oof = np.zeros(len(df), dtype=np.float64)
    random_overlaps: list[int] = []
    random_sample_overlaps: list[int] = []

    for train_idx, val_idx in random_splits:
        train_ents = set(entities[train_idx])
        val_ents = set(entities[val_idx])
        overlap_ents = train_ents.intersection(val_ents)
        random_overlaps.append(len(overlap_ents))
        random_sample_overlaps.append(int(sum(1 for e in entities[val_idx] if e in train_ents)))

        model = lgb.LGBMClassifier(**params)
        model.fit(X.iloc[train_idx], y[train_idx])
        random_oof[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]

    random_metrics = compute_classification_metrics(y, random_oof, threshold=threshold)

    # 2. Stratified Group CV (strictly entity-disjoint)
    grouped_folds = get_grouped_cv_splits(df, n_splits=n_splits, random_state=random_state)
    grouped_oof = np.zeros(len(df), dtype=np.float64)
    grouped_overlaps: list[int] = []
    fold_distribution: list[dict[str, Any]] = []

    for fold in grouped_folds:
        train_ents = set(entities[fold.train_idx])
        val_ents = set(entities[fold.val_idx])
        overlap_count = len(train_ents.intersection(val_ents))
        assert overlap_count == 0, "Grouped split must have zero entity overlap!"
        grouped_overlaps.append(overlap_count)

        model = lgb.LGBMClassifier(**params)
        model.fit(X.iloc[fold.train_idx], y[fold.train_idx])
        grouped_oof[fold.val_idx] = model.predict_proba(X.iloc[fold.val_idx])[:, 1]

        fold_distribution.append(
            {
                "fold": fold.fold,
                "train_size": fold.train_size,
                "val_size": fold.val_size,
                "train_unique_entities": fold.train_unique_entities,
                "val_unique_entities": fold.val_unique_entities,
                "val_positive_rate": fold.val_positive_rate,
            }
        )

    grouped_metrics = compute_classification_metrics(y, grouped_oof, threshold=threshold)
    group_summary = summarize_entity_groups(df)

    avg_random_overlap = int(round(float(np.mean(random_overlaps))))
    avg_random_sample_overlap = int(round(float(np.mean(random_sample_overlaps))))

    return {
        "model_version": model_version,
        "evaluation_dataset": evaluation_dataset,
        "grouping_column": "effective_entity",
        "random_split": {
            "split_strategy": "stratified_random",
            "pr_auc": random_metrics["pr_auc"],
            "roc_auc": random_metrics["roc_auc"],
            "fpr_at_tpr": random_metrics["fpr_at_tpr"],
            "threshold": round(float(threshold), 4),
        },
        "grouped_split": {
            "split_strategy": "stratified_group_kfold",
            "group_column": "effective_entity",
            "pr_auc": grouped_metrics["pr_auc"],
            "roc_auc": grouped_metrics["roc_auc"],
            "fpr_at_tpr": grouped_metrics["fpr_at_tpr"],
            "threshold": round(float(threshold), 4),
        },
        "leakage_audit": {
            "overlapping_entities": 0,
            "random_split_overlap_count": avg_random_overlap,
            "grouped_split_overlap_count": 0,
            "random_split_sample_overlap_count": avg_random_sample_overlap,
            "interpretation": (
                "Random splitting can overestimate generalization when related URLs from the "
                "same effective_entity appear in both training and validation partitions. "
                "Entity-grouped evaluation enforces zero entity overlap to measure unseen-entity generalization."
            ),
        },
        "training_metadata": {
            "dataset_size": int(len(df)),
            "unique_entities": int(group_summary["unique_entities"]),
            "fold_count": int(n_splits),
            "calibration_method": calibration_method,
        },
        "group_size_distribution": group_summary,
        "fold_distribution": fold_distribution,
    }
