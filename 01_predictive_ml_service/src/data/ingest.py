"""Data ingestion module."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


def load_raw_data(path: str | Path, **read_kwargs: Any) -> pd.DataFrame:
    """Load raw tabular data from CSV or Parquet.

    Args:
        path: File path to raw dataset.
        **read_kwargs: Additional arguments passed to pandas read function.

    Returns:
        Loaded DataFrame.
    """
    path = Path(path)
    logger.info("Loading raw data from %s", path)

    if not path.exists():
        raise FileNotFoundError(f"Raw data not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, **read_kwargs)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path, **read_kwargs)
    raise ValueError(f"Unsupported file format: {suffix}")


def save_processed_data(df: pd.DataFrame, path: str | Path) -> Path:
    """Persist processed DataFrame to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df.to_csv(path, index=False)
    elif suffix in {".parquet", ".pq"}:
        df.to_parquet(path, index=False)
    else:
        raise ValueError(f"Unsupported output format: {suffix}")
    logger.info("Saved processed data to %s (%d rows)", path, len(df))
    return path
