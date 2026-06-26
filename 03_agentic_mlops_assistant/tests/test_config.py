"""Tests for YAML configuration loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.utils.config import get_nested, load_config


def test_load_default_config() -> None:
    config = load_config("configs/default.yaml")
    assert config["project"]["name"] == "agentic-mlops-assistant"
    assert config["agent"]["require_human_approval"] is True


def test_get_nested_returns_policy_threshold() -> None:
    config = load_config("configs/default.yaml")
    min_auc = get_nested(config, "policies.min_roc_auc")
    assert isinstance(min_auc, float)


def test_load_config_raises_for_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        load_config(Path("configs/does_not_exist.yaml"))
