"""Data validation module."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)

# Columns that would leak target information if used as features
DEFAULT_LEAKAGE_COLUMNS = frozenset(
    {"churn", "is_churn", "churned", "churn_label", "target", "y"}
)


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
    min_rows: int = 50,
    id_column: str | None = None,
    feature_columns: list[str] | None = None,
    leakage_columns: frozenset[str] | None = None,
) -> ValidationResult:
    """Run schema and quality checks on a tabular dataset.

    Args:
        df: Input DataFrame.
        required_columns: Columns that must be present.
        target_column: Supervised learning target column.
        max_missing_rate: Maximum allowed missing fraction per column.
        min_rows: Minimum acceptable row count.
        id_column: Identifier column (excluded from leakage checks on features).
        feature_columns: Feature columns checked for target leakage.
        leakage_columns: Known target-derived column names to reject in features.

    Returns:
        ValidationResult with pass/fail status and diagnostic details.
    """
    errors: list[str] = []
    warnings: list[str] = []
    required_columns = required_columns or []
    leakage_columns = leakage_columns or DEFAULT_LEAKAGE_COLUMNS

    if df.empty:
        errors.append("Dataset is empty")
        return ValidationResult(is_valid=False, errors=errors)

    if len(df.columns) != len(set(df.columns)):
        errors.append("Duplicate column names detected")

    if len(df) < min_rows:
        warnings.append(f"Row count {len(df)} is below recommended minimum {min_rows}")

    empty_cols = [col for col in df.columns if df[col].isna().all()]
    if empty_cols:
        errors.append(f"Fully empty columns: {empty_cols}")

    missing_required = [col for col in required_columns if col not in df.columns]
    if missing_required:
        errors.append(f"Missing required columns: {missing_required}")

    if target_column and target_column not in df.columns:
        errors.append(f"Target column '{target_column}' not found")

    if feature_columns and target_column:
        leaked = [
            col
            for col in feature_columns
            if col != id_column and col.lower() in {c.lower() for c in leakage_columns}
        ]
        if target_column in feature_columns:
            leaked.append(target_column)
        if leaked:
            errors.append(f"Target leakage in feature columns: {sorted(set(leaked))}")

    missing_rates = df.isnull().mean()
    high_missing = missing_rates[missing_rates > max_missing_rate]
    for col, rate in high_missing.items():
        warnings.append(
            f"Column '{col}' missing rate {rate:.2%} exceeds {max_missing_rate:.0%}"
        )

    stats: dict[str, Any] = {
        "n_rows": len(df),
        "n_columns": len(df.columns),
        "missing_rates": {k: float(v) for k, v in missing_rates.to_dict().items()},
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }
    if target_column and target_column in df.columns:
        stats["target_distribution"] = df[target_column].value_counts().to_dict()

    is_valid = len(errors) == 0
    status = "passed" if is_valid else "failed"
    logger.info("Validation %s: %d errors, %d warnings", status, len(errors), len(warnings))
    return ValidationResult(is_valid=is_valid, errors=errors, warnings=warnings, stats=stats)
