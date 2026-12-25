"""Unit tests for effective-entity grouping and leakage assertions."""

from __future__ import annotations

import pandas as pd
import pytest

from linkshield_ml.datasets.grouping import (
    assign_effective_entity,
    summarize_entity_groups,
    verify_no_entity_overlap,
)


def test_assign_effective_entity_groups_subdomains_together() -> None:
    df = pd.DataFrame(
        {
            "url": [
                "https://www.example.com/a",
                "https://login.sub.example.com/b",
                "https://example.org/c",
                "http://203.0.113.10/login",
                "http://203.0.113.10:8080/verify",
            ],
            "label": [0, 0, 0, 1, 1],
        }
    )
    grouped = assign_effective_entity(df)
    assert grouped["effective_entity"].tolist() == [
        "example.com",
        "example.com",
        "example.org",
        "ip:203.0.113.10",
        "ip:203.0.113.10",
    ]


def test_verify_no_entity_overlap_passes_when_disjoint() -> None:
    verify_no_entity_overlap(["a.com", "b.com"], ["c.com", "d.com"])


def test_verify_no_entity_overlap_raises_on_leakage() -> None:
    with pytest.raises(AssertionError, match="Entity leakage detected"):
        verify_no_entity_overlap(["a.com", "b.com"], ["b.com", "c.com"])


def test_summarize_entity_groups() -> None:
    df = pd.DataFrame(
        {
            "effective_entity": ["a.com", "a.com", "a.com", "b.com", "c.com"],
        }
    )
    summary = summarize_entity_groups(df)
    assert summary["unique_entities"] == 3
    assert summary["min_group_size"] == 1
    assert summary["max_group_size"] == 3
