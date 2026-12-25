"""Domain-grouped cross-validation and untouched group-disjoint final test splitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from linkshield_ml.datasets.grouping import verify_no_entity_overlap


@dataclass(frozen=True)
class GroupedFoldInfo:
    """Metadata and indices for a single entity-grouped CV fold."""

    fold: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    train_size: int
    val_size: int
    train_positive_rate: float
    val_positive_rate: float
    train_unique_entities: int
    val_unique_entities: int


def split_dev_test_grouped(
    df: pd.DataFrame,
    *,
    n_splits: int = 5,
    test_fold_index: int = 0,
    random_state: int = 42,
    label_col: str = "label",
    group_col: str = "effective_entity",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split dataset into a development partition and an untouched group-disjoint final test partition."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(cv.split(df, df[label_col], df[group_col]))
    dev_idx, test_idx = splits[test_fold_index]

    dev_df = df.iloc[dev_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    verify_no_entity_overlap(dev_df[group_col], test_df[group_col])

    metadata = {
        "strategy": "stratified_group_kfold_holdout",
        "group_column": group_col,
        "dev_rows": int(len(dev_df)),
        "test_rows": int(len(test_df)),
        "dev_unique_entities": int(dev_df[group_col].nunique()),
        "test_unique_entities": int(test_df[group_col].nunique()),
        "dev_positive_rate": round(float(dev_df[label_col].mean()), 6),
        "test_positive_rate": round(float(test_df[label_col].mean()), 6),
        "entity_overlap": 0,
    }
    return dev_df, test_df, metadata


def get_grouped_cv_splits(
    df: pd.DataFrame,
    *,
    n_splits: int = 5,
    random_state: int = 42,
    label_col: str = "label",
    group_col: str = "effective_entity",
) -> list[GroupedFoldInfo]:
    """Generate StratifiedGroupKFold splits and strictly assert zero entity overlap per fold."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    y = df[label_col].to_numpy()
    groups = df[group_col].to_numpy()

    folds: list[GroupedFoldInfo] = []
    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(df, y, groups)):
        train_entities = groups[train_idx]
        val_entities = groups[val_idx]
        verify_no_entity_overlap(train_entities, val_entities)

        folds.append(
            GroupedFoldInfo(
                fold=fold_idx,
                train_idx=train_idx,
                val_idx=val_idx,
                train_size=int(len(train_idx)),
                val_size=int(len(val_idx)),
                train_positive_rate=round(float(y[train_idx].mean()), 6),
                val_positive_rate=round(float(y[val_idx].mean()), 6),
                train_unique_entities=int(len(set(train_entities))),
                val_unique_entities=int(len(set(val_entities))),
            )
        )
    return folds
