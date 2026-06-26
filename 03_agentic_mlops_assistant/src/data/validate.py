"""Validate artifact inputs."""

from __future__ import annotations

from pathlib import Path


def validate_artifact_path(path: str) -> bool:
    return Path(path).exists()
