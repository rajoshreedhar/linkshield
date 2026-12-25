"""Stratified random splitting used strictly for leakage demonstration (never final reporting)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def get_random_cv_splits(
    df: pd.DataFrame,
    *,
    n_splits: int = 5,
    random_state: int = 42,
    label_col: str = "label",
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate StratifiedKFold splits ignoring effective_entity (for leakage auditing only)."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    y = df[label_col].to_numpy()
    return list(cv.split(df, y))
