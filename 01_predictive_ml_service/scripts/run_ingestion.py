#!/usr/bin/env python3
"""Run data ingestion pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.ingest import load_raw_data, save_processed_data
from src.data.validate import validate_dataset
from src.utils.config import load_config
from src.utils.logging import setup_logging
from src.utils.paths import ensure_dirs


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest raw data")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--input", default=None, help="Override input path")
    parser.add_argument("--output", default="data/processed/ingested.parquet")
    args = parser.parse_args()

    setup_logging()
    ensure_dirs()
    config = load_config(args.config)
    data_cfg = config.get("data", {})
    input_path = args.input or data_cfg.get("sample_path", "data/sample/sample_churn.csv")

    df = load_raw_data(input_path)
    result = validate_dataset(
        df,
        required_columns=data_cfg.get("validation", {}).get("required_columns"),
        target_column=data_cfg.get("target_column"),
        max_missing_rate=data_cfg.get("validation", {}).get("max_missing_rate", 0.3),
    )
    if not result.is_valid:
        raise SystemExit(f"Validation failed: {result.errors}")

    save_processed_data(df, Path(args.output))
    print(f"Ingestion complete: {len(df)} rows -> {args.output}")


if __name__ == "__main__":
    main()
