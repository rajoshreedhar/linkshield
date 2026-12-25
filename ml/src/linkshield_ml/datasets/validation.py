"""Dataset validation checks for schema, integrity, entity consistency, and balance."""

from __future__ import annotations

from typing import Any

import pandas as pd

from linkshield_ml.datasets.grouping import summarize_entity_groups
from linkshield_ml.datasets.loader import REQUIRED_COLUMNS
from linkshield_ml.parsing.url_parser import parse_url


def validate_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Validate dataset schema, nulls, labels, duplicates, and entity consistency.

    Raises ``ValueError`` if any mandatory check fails. Returns a summary dict when valid.
    """
    errors: list[str] = []

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    if df.empty:
        raise ValueError("Dataset is empty.")

    # Null and blank checks
    for col in REQUIRED_COLUMNS:
        null_count = int(df[col].isna().sum())
        if null_count > 0:
            errors.append(f"Column '{col}' contains {null_count} null values.")

    for col in ("url", "effective_entity", "source"):
        blank_count = int((df[col].astype(str).str.strip() == "").sum())
        if blank_count > 0:
            errors.append(f"Column '{col}' contains {blank_count} blank values.")

    # Label validation
    unique_labels = set(df["label"].dropna().unique().tolist())
    if not unique_labels.issubset({0, 1}):
        errors.append(f"Invalid label values found: {sorted(unique_labels - {0, 1})}")
    if unique_labels != {0, 1}:
        errors.append(f"Both classes (0 and 1) must be present; found {sorted(unique_labels)}")

    # Duplicate URL check
    dup_count = int(df["url"].duplicated().sum())
    if dup_count > 0:
        errors.append(f"Found {dup_count} duplicate URLs.")

    # Entity consistency check
    recomputed = [parse_url(u).effective_entity for u in df["url"].astype(str).tolist()]
    mismatches = int((df["effective_entity"].astype(str) != pd.Series(recomputed, index=df.index)).sum())
    if mismatches > 0:
        errors.append(f"Found {mismatches} rows where effective_entity does not match offline parser.")

    if errors:
        raise ValueError("Dataset validation failed:\n- " + "\n- ".join(errors))

    label_counts = df["label"].value_counts().to_dict()
    group_summary = summarize_entity_groups(df)

    return {
        "row_count": int(len(df)),
        "class_distribution": {int(k): int(v) for k, v in label_counts.items()},
        "positive_rate": round(float(df["label"].mean()), 4),
        "duplicate_urls": 0,
        "entity_mismatches": 0,
        **group_summary,
    }
