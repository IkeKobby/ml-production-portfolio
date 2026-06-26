"""Tests for ranking training placeholder."""

from src.training.train import train_ranker


def test_train_ranker_placeholder() -> None:
    result = train_ranker(None)
    assert result["status"] == "placeholder"
