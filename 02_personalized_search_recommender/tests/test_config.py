"""Tests for YAML configuration loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.utils.config import get_nested, load_config


def test_load_default_config() -> None:
    config = load_config("configs/default.yaml")
    assert config["project"]["name"] == "personalized-search-recommender"
    assert "retrieval" in config


def test_get_nested_returns_value() -> None:
    config = load_config("configs/default.yaml")
    assert get_nested(config, "retrieval.keyword_weight") is not None


def test_load_config_raises_for_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        load_config(Path("configs/does_not_exist.yaml"))
