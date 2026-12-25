"""Deterministic lexical feature extraction shared by training and inference."""

from linkshield_ml.features.entropy import shannon_entropy
from linkshield_ml.features.feature_pipeline import (
    FeaturePipeline,
    extract_feature_frame,
    extract_feature_vector,
    extract_summary_features,
)
from linkshield_ml.features.feature_schema import (
    FEATURE_DESCRIPTIONS,
    FEATURE_NAMES,
    FEATURE_VERSION,
)
from linkshield_ml.features.lexical_features import extract_lexical_features

__all__ = [
    "FEATURE_DESCRIPTIONS",
    "FEATURE_NAMES",
    "FEATURE_VERSION",
    "FeaturePipeline",
    "extract_feature_frame",
    "extract_feature_vector",
    "extract_lexical_features",
    "extract_summary_features",
    "shannon_entropy",
]
