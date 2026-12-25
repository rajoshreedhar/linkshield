"""Dataset generation, loading, validation, and effective-entity grouping."""

from linkshield_ml.datasets.generator import GeneratorConfig, generate_synthetic_dataset
from linkshield_ml.datasets.grouping import (
    assign_effective_entity,
    extract_effective_entity_series,
    summarize_entity_groups,
    verify_no_entity_overlap,
)
from linkshield_ml.datasets.loader import REQUIRED_COLUMNS, load_dataset, save_dataset
from linkshield_ml.datasets.validation import validate_dataset

__all__ = [
    "GeneratorConfig",
    "REQUIRED_COLUMNS",
    "assign_effective_entity",
    "extract_effective_entity_series",
    "generate_synthetic_dataset",
    "load_dataset",
    "save_dataset",
    "summarize_entity_groups",
    "validate_dataset",
    "verify_no_entity_overlap",
]
