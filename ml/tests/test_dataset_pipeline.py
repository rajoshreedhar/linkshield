"""Unit tests for deterministic synthetic dataset generation and validation."""

from __future__ import annotations

import pandas as pd
import pytest

from linkshield_ml.datasets import (
    GeneratorConfig,
    generate_synthetic_dataset,
    validate_dataset,
)


def test_generator_is_reproducible_and_valid() -> None:
    cfg = GeneratorConfig(seed=123, num_entities=60, min_urls_per_entity=3, max_urls_per_entity=6)
    df1 = generate_synthetic_dataset(cfg)
    df2 = generate_synthetic_dataset(cfg)

    pd.testing.assert_frame_equal(df1, df2)
    report = validate_dataset(df1)
    assert report["row_count"] >= 180
    assert report["unique_entities"] >= 40
    assert report["duplicate_urls"] == 0
    assert report["entity_mismatches"] == 0
    assert 0.25 < report["positive_rate"] < 0.75


def test_validator_rejects_entity_mismatch_and_duplicates() -> None:
    df = pd.DataFrame(
        {
            "url": ["https://example.com/a", "https://example.org/b"],
            "label": [0, 1],
            "effective_entity": ["wrong.com", "example.org"],
            "source": ["test", "test"],
        }
    )
    with pytest.raises(ValueError, match="effective_entity does not match"):
        validate_dataset(df)

    dup_df = pd.DataFrame(
        {
            "url": ["https://example.com/a", "https://example.com/a"],
            "label": [0, 1],
            "effective_entity": ["example.com", "example.com"],
            "source": ["test", "test"],
        }
    )
    with pytest.raises(ValueError, match="duplicate URLs"):
        validate_dataset(dup_df)
