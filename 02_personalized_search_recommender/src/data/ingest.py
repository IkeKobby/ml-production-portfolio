"""Item metadata ingestion."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


def load_items(path: str | Path) -> pd.DataFrame:
    """Load item catalog from JSON or CSV."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Item catalog not found: {path}")

    if path.suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            records = json.load(f)
        return pd.DataFrame(records)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported format: {path.suffix}")


def save_items(df: pd.DataFrame, path: str | Path) -> Path:
    """Persist item catalog."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".json":
        df.to_json(path, orient="records", indent=2)
    else:
        df.to_csv(path, index=False)
    logger.info("Saved %d items to %s", len(df), path)
    return path
