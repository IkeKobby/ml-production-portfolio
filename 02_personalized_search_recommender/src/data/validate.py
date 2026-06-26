"""Item catalog validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ValidationResult:
    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


REQUIRED_ITEM_FIELDS = ["item_id", "title", "item_type", "description"]


def validate_items(df: pd.DataFrame, required_fields: list[str] | None = None) -> ValidationResult:
    """Validate item metadata schema and quality."""
    required_fields = required_fields or REQUIRED_ITEM_FIELDS
    errors: list[str] = []
    warnings: list[str] = []

    if df.empty:
        return ValidationResult(is_valid=False, errors=["Item catalog is empty"])

    missing = [f for f in required_fields if f not in df.columns]
    if missing:
        errors.append(f"Missing fields: {missing}")

    if "item_id" in df.columns and df["item_id"].duplicated().any():
        warnings.append("Duplicate item_id values detected")

    stats = {
        "n_items": len(df),
        "item_types": df["item_type"].value_counts().to_dict() if "item_type" in df.columns else {},
    }
    is_valid = len(errors) == 0
    logger.info("Item validation %s", "passed" if is_valid else "failed")
    return ValidationResult(is_valid=is_valid, errors=errors, warnings=warnings, stats=stats)
