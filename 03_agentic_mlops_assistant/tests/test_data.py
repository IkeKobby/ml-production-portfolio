"""Tests for artifact validation."""

from src.data.validate import validate_artifact_path


def test_validate_missing_path() -> None:
    assert validate_artifact_path("nonexistent.json") is False
