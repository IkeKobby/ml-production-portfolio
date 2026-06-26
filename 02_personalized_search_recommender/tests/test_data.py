"""Tests for item data pipeline."""

from src.data.ingest import load_items
from src.data.validate import validate_items


def test_load_items() -> None:
    df = load_items("data/sample/items.json")
    assert len(df) >= 3


def test_validate_items() -> None:
    df = load_items("data/sample/items.json")
    result = validate_items(df)
    assert result.is_valid
