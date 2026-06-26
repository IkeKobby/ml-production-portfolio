"""Text preprocessing for search and embeddings."""

from __future__ import annotations

import re

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


def clean_text(text: str) -> str:
    """Basic text normalization."""
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def preprocess_items(df: pd.DataFrame) -> pd.DataFrame:
    """Add cleaned text fields for retrieval."""
    result = df.copy()
    for col in ("title", "description", "tags"):
        if col in result.columns:
            result[f"{col}_clean"] = result[col].apply(clean_text)

    if "title_clean" in result.columns and "description_clean" in result.columns:
        result["search_text"] = result["title_clean"] + " " + result["description_clean"]
    elif "title" in result.columns:
        result["search_text"] = result["title"].apply(clean_text)

    logger.info("Preprocessed %d items", len(result))
    return result
