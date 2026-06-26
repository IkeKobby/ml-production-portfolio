"""Tests for feature and embedding building."""

from src.data.ingest import load_items
from src.data.preprocess import preprocess_items
from src.features.build_features import build_item_features


def test_build_item_features() -> None:
    df = preprocess_items(load_items("data/sample/items.json"))
    result = build_item_features(df)
    assert "embedding" in result.columns
