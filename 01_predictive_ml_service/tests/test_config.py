"""Tests for YAML configuration loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.utils.config import get_nested, load_config


def test_load_default_config() -> None:
    config = load_config("configs/default.yaml")
    assert config["project"]["name"] == "predictive-ml-service"
    assert config["data"]["target_column"] == "churn"
    assert "training" in config


def test_get_nested_returns_value() -> None:
    config = load_config("configs/default.yaml")
    assert get_nested(config, "inference.probability_threshold") == 0.5


def test_get_nested_returns_default_for_missing_key() -> None:
    config = load_config("configs/default.yaml")
    assert get_nested(config, "missing.key", default="fallback") == "fallback"


def test_load_config_raises_for_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        load_config(Path("configs/does_not_exist.yaml"))
