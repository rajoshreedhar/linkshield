"""Dataset generation, loading, validation, and effective-entity grouping."""

from linkshield_ml.datasets.grouping import (
    assign_effective_entity,
    extract_effective_entity_series,
    summarize_entity_groups,
    verify_no_entity_overlap,
)

__all__ = [
    "assign_effective_entity",
    "extract_effective_entity_series",
    "summarize_entity_groups",
    "verify_no_entity_overlap",
]
