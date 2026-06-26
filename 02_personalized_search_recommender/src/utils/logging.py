"""Logging setup utilities."""

from __future__ import annotations

import logging
import logging.config
from pathlib import Path

import yaml


def setup_logging(
    config_path: str | Path = "configs/logging.yaml",
    default_level: int = logging.INFO,
) -> None:
    """Configure application logging from YAML file or fallback to basic config."""
    path = Path(config_path)
    if path.exists():
        logs_dir = Path("logs")
        logs_dir.mkdir(exist_ok=True)
        with path.open("r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        logging.config.dictConfig(config)
    else:
        logging.basicConfig(
            level=default_level,
            format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        )


def get_logger(name: str, level: int | None = None) -> logging.Logger:
    """Return a named logger, optionally overriding level."""
    logger = logging.getLogger(name)
    if level is not None:
        logger.setLevel(level)
    return logger
