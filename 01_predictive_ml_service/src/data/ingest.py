"""Data ingestion module."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)

CONTRACT_TYPES = ["Month-to-month", "One year", "Two year"]
INTERNET_SERVICES = ["DSL", "Fiber optic", "No"]
PAYMENT_METHODS = ["Electronic check", "Mailed check", "Bank transfer", "Credit card"]


def generate_sample_churn_dataset(
    n_rows: int = 2000,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic synthetic customer churn dataset for local development.

    The distribution mimics telecom-style churn patterns so baseline models
    produce meaningful metrics. Replace with a licensed production export later.

    Args:
        n_rows: Number of customer records to generate.
        random_seed: Random seed for reproducibility.

    Returns:
        DataFrame with customer features and binary churn target.
    """
    rng = np.random.default_rng(random_seed)
    n_rows = max(n_rows, 50)

    tenure = rng.integers(1, 72, size=n_rows)
    contract_idx = rng.choice(len(CONTRACT_TYPES), size=n_rows, p=[0.45, 0.30, 0.25])
    contract_type = [CONTRACT_TYPES[i] for i in contract_idx]
    internet_idx = rng.choice(len(INTERNET_SERVICES), size=n_rows, p=[0.30, 0.45, 0.25])
    internet_service = [INTERNET_SERVICES[i] for i in internet_idx]
    payment_idx = rng.choice(len(PAYMENT_METHODS), size=n_rows)
    payment_method = [PAYMENT_METHODS[i] for i in payment_idx]

    monthly_charges = np.clip(
        20.0
        + tenure * rng.normal(0.05, 0.3, size=n_rows)
        + (internet_idx == 1) * rng.normal(25, 8, size=n_rows)
        + (contract_idx == 0) * rng.normal(12, 5, size=n_rows)
        + rng.normal(0, 8, size=n_rows),
        18.0,
        120.0,
    )
    total_charges = monthly_charges * tenure * rng.uniform(0.85, 1.15, size=n_rows)

    # Churn probability driven by tenure, contract, and charges (no leakage columns)
    churn_logit = (
        -1.2
        - 0.04 * tenure
        + 0.8 * (contract_idx == 0)
        + 0.35 * (internet_idx == 1)
        + 0.25 * (payment_idx == 0)
        + 0.015 * (monthly_charges - 50)
        + rng.normal(0, 0.4, size=n_rows)
    )
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    churn = (rng.random(n_rows) < churn_prob).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"C{i:05d}" for i in range(1, n_rows + 1)],
            "tenure": tenure,
            "monthly_charges": np.round(monthly_charges, 2),
            "total_charges": np.round(total_charges, 2),
            "contract_type": contract_type,
            "internet_service": internet_service,
            "payment_method": payment_method,
            "churn": churn,
        }
    )
    logger.info(
        "Generated synthetic churn dataset: %d rows, churn_rate=%.2f%%", n_rows, churn.mean() * 100
    )
    return df


def load_raw_data(path: str | Path, **read_kwargs: Any) -> pd.DataFrame:
    """Load tabular data from CSV or Parquet.

    Args:
        path: File path to the dataset.
        **read_kwargs: Additional arguments passed to pandas read function.

    Returns:
        Loaded DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file format is unsupported.
    """
    path = Path(path)
    logger.info("Loading raw data from %s", path)

    if not path.exists():
        raise FileNotFoundError(f"Raw data not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, **read_kwargs)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path, **read_kwargs)
    raise ValueError(f"Unsupported file format: {suffix}")


def load_dataset(
    path: str | Path | None = None,
    *,
    generate_if_missing: bool = True,
    n_rows: int = 2000,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Load a dataset from disk or generate a synthetic sample when unavailable.

    Args:
        path: Optional path to CSV/Parquet. When None, only generation is used.
        generate_if_missing: Generate synthetic data when path is missing.
        n_rows: Rows for synthetic generation.
        random_seed: Seed for synthetic generation.

    Returns:
        Loaded or generated DataFrame.
    """
    if path is not None:
        path = Path(path)
        if path.exists():
            return load_raw_data(path)
        if not generate_if_missing:
            raise FileNotFoundError(f"Dataset not found: {path}")
        logger.warning("Dataset missing at %s — generating synthetic sample", path)

    return generate_sample_churn_dataset(n_rows=n_rows, random_seed=random_seed)


def save_processed_data(df: pd.DataFrame, path: str | Path) -> Path:
    """Persist a processed DataFrame to CSV or Parquet."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df.to_csv(path, index=False)
    elif suffix in {".parquet", ".pq"}:
        df.to_parquet(path, index=False)
    else:
        raise ValueError(f"Unsupported output format: {suffix}")
    logger.info("Saved processed data to %s (%d rows)", path, len(df))
    return path
