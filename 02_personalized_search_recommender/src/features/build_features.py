"""Embedding and feature building for recommender."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


def generate_embeddings(texts: list[str], model_name: str | None = None) -> np.ndarray:
    """Generate dense embeddings for text items.

    TODO: Integrate sentence-transformers or OpenAI-compatible API.

    Returns:
        Placeholder random embeddings for scaffold.
    """
    model_name = model_name or "placeholder"
    logger.info(
        "Generating embeddings for %d texts (model=%s, placeholder)", len(texts), model_name
    )
    rng = np.random.default_rng(42)
    return rng.normal(size=(len(texts), 384)).astype(np.float32)


def build_item_features(df: pd.DataFrame, config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Attach embedding vectors and feature columns to items."""
    config = config or {}
    result = df.copy()
    texts = result.get("search_text", result.get("title", pd.Series([""] * len(result)))).tolist()
    embeddings = generate_embeddings(texts, config.get("retrieval", {}).get("embedding_model"))
    result["embedding"] = list(embeddings)
    return result
