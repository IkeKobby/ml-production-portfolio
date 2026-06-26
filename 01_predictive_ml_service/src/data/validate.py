"""Data validation module."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ValidationResult:
    """Result of dataset validation checks."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


def validate_dataset(
    df: pd.DataFrame,
    required_columns: list[str] | None = None,
    target_column: str | None = None,
    max_missing_rate: float = 0.3,
) -> ValidationResult:
    """Run basic schema and quality checks on a tabular dataset.

    Args:
        df: Input DataFrame.
        required_columns: Columns that must be present.
        target_column: Optional target column for supervised learning.
        max_missing_rate: Maximum allowed fraction of missing values per column.

    Returns:
        ValidationResult with pass/fail status and details.
    """
    errors: list[str] = []
    warnings: list[str] = []
    required_columns = required_columns or []

    if df.empty:
        errors.append("Dataset is empty")
        return ValidationResult(is_valid=False, errors=errors)

    missing_required = [col for col in required_columns if col not in df.columns]
    if missing_required:
        errors.append(f"Missing required columns: {missing_required}")

    if target_column and target_column not in df.columns:
        errors.append(f"Target column '{target_column}' not found")

    missing_rates = df.isnull().mean()
    high_missing = missing_rates[missing_rates > max_missing_rate]
    for col, rate in high_missing.items():
        warnings.append(f"Column '{col}' missing rate {rate:.2%} exceeds {max_missing_rate:.0%}")

    stats = {
        "n_rows": len(df),
        "n_columns": len(df.columns),
        "missing_rates": missing_rates.to_dict(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }

    is_valid = len(errors) == 0
    status = "passed" if is_valid else "failed"
    logger.info("Validation %s: %d errors, %d warnings", status, len(errors), len(warnings))
    return ValidationResult(is_valid=is_valid, errors=errors, warnings=warnings, stats=stats)
