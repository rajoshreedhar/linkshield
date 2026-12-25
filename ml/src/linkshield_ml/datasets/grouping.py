"""Effective-entity grouping utilities for domain-disjoint ML evaluation."""

from __future__ import annotations

from typing import Iterable

import pandas as pd

from linkshield_ml.parsing.url_parser import parse_url


def extract_effective_entity_series(
    urls: Iterable[str],
    *,
    tenant_aware_shared_hosting: bool = False,
) -> list[str]:
    """Extract the ``effective_entity`` grouping key for each URL."""
    return [
        parse_url(u, tenant_aware_shared_hosting=tenant_aware_shared_hosting).effective_entity
        for u in urls
    ]


def assign_effective_entity(
    df: pd.DataFrame,
    url_col: str = "url",
    entity_col: str = "effective_entity",
    *,
    tenant_aware_shared_hosting: bool = False,
) -> pd.DataFrame:
    """Return a copy of ``df`` with ``effective_entity`` populated from ``url_col``."""
    out = df.copy()
    out[entity_col] = extract_effective_entity_series(
        out[url_col].astype(str).tolist(),
        tenant_aware_shared_hosting=tenant_aware_shared_hosting,
    )
    return out


def verify_no_entity_overlap(
    train_entities: Iterable[str],
    validation_entities: Iterable[str],
) -> None:
    """Assert that training and validation entity sets are strictly disjoint."""
    train_set = set(train_entities)
    val_set = set(validation_entities)
    overlap = train_set.intersection(val_set)
    assert not overlap, (
        f"Entity leakage detected: {len(overlap)} overlapping entities "
        f"(sample: {sorted(overlap)[:5]})"
    )


def summarize_entity_groups(
    df: pd.DataFrame,
    entity_col: str = "effective_entity",
) -> dict[str, float | int]:
    """Compute summary statistics over entity group sizes."""
    counts = df[entity_col].value_counts()
    if counts.empty:
        return {
            "unique_entities": 0,
            "min_group_size": 0,
            "median_group_size": 0.0,
            "mean_group_size": 0.0,
            "max_group_size": 0,
        }
    return {
        "unique_entities": int(counts.shape[0]),
        "min_group_size": int(counts.min()),
        "median_group_size": float(counts.median()),
        "mean_group_size": float(counts.mean()),
        "max_group_size": int(counts.max()),
    }
