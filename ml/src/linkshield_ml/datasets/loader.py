"""Dataset loading and saving utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = ("url", "label", "effective_entity", "source")


def save_dataset(df: pd.DataFrame, path: str | Path) -> Path:
    """Persist a dataset DataFrame to CSV with canonical column ordering."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df[list(REQUIRED_COLUMNS)].to_csv(out_path, index=False)
    return out_path


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a dataset CSV with explicit string types for URL/entity/source."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {in_path}")
    df = pd.read_csv(
        in_path,
        dtype={
            "url": "string",
            "effective_entity": "string",
            "source": "string",
        },
        keep_default_na=True,
    )
    return df
