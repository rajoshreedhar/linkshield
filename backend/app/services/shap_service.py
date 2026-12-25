"""TreeSHAP feature attribution service for the LightGBM component."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.core.model_loader import ModelBundle
from app.schemas.scan import Attribution


def compute_lightgbm_attributions(
    feature_df: pd.DataFrame,
    raw_features: dict[str, float | int],
    bundle: ModelBundle,
    *,
    top_k: int = 6,
) -> list[Attribution]:
    """Compute top-K TreeSHAP attributions for the LightGBM model.

    Note: TreeSHAP explains the LightGBM component specifically, not the CNN branch.
    """
    shap_values = bundle.tree_explainer.shap_values(feature_df)

    # LightGBM binary TreeExplainer may return either a 2-element list [neg, pos] or 2D array
    if isinstance(shap_values, list):
        row_shap = np.asarray(shap_values[-1], dtype=np.float64).reshape(-1)
    else:
        arr = np.asarray(shap_values, dtype=np.float64)
        if arr.ndim == 3:
            row_shap = arr[0, :, -1]
        else:
            row_shap = arr.reshape(-1)

    feature_names = list(bundle.feature_pipeline.feature_names)
    ranked_indices = np.argsort(np.abs(row_shap))[::-1][:top_k]

    attributions: list[Attribution] = []
    for idx in ranked_indices:
        name = feature_names[int(idx)]
        impact = round(float(row_shap[int(idx)]), 6)
        direction = "risk_increasing" if impact >= 0.0 else "risk_decreasing"
        value = raw_features.get(name, 0)
        description = bundle.feature_descriptions.get(
            name,
            f"Lexical feature '{name}' contributed to the LightGBM score.",
        )
        attributions.append(
            Attribution(
                feature=name,
                value=value,
                impact=impact,
                direction=direction,
                description=description,
            )
        )

    return attributions
