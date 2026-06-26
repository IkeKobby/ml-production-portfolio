#!/usr/bin/env python3
"""Run data ingestion pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.ingest import generate_sample_churn_dataset, load_dataset, save_processed_data
from src.data.validate import validate_dataset
from src.features.build_features import resolve_feature_columns
from src.utils.config import load_config
from src.utils.logging import setup_logging
from src.utils.paths import ensure_dirs


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest and validate churn dataset")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--input", default=None, help="Override input path")
    parser.add_argument("--output", default="data/processed/churn_train.parquet")
    parser.add_argument("--generate", action="store_true", help="Force synthetic generation")
    parser.add_argument("--n-rows", type=int, default=None, help="Rows for synthetic data")
    args = parser.parse_args()

    setup_logging()
    ensure_dirs()
    config = load_config(args.config)
    data_cfg = config.get("data", {})
    monitor_cfg = config.get("monitoring", {})
    gen_cfg = data_cfg.get("generator", {})
    n_rows = args.n_rows or gen_cfg.get("n_rows", 2000)
    seed = config.get("project", {}).get("random_seed", 42)

    if args.generate:
        df = generate_sample_churn_dataset(n_rows=n_rows, random_seed=seed)
        print(f"Generated synthetic dataset: {len(df)} rows")
    else:
        input_path = args.input or str(
            Path(data_cfg.get("processed_path", "data/processed")) / "churn_train.parquet"
        )
        df = load_dataset(
            input_path,
            generate_if_missing=True,
            n_rows=n_rows,
            random_seed=seed,
        )
        print(f"Loaded dataset ({len(df)} rows) from {input_path}")

    numeric_cols, categorical_cols = resolve_feature_columns(config)
    result = validate_dataset(
        df,
        required_columns=data_cfg.get("validation", {}).get("required_columns"),
        target_column=data_cfg.get("target_column"),
        max_missing_rate=data_cfg.get("validation", {}).get("max_missing_rate", 0.3),
        min_rows=data_cfg.get("validation", {}).get("min_rows", 50),
        id_column=data_cfg.get("id_column"),
        feature_columns=numeric_cols + categorical_cols,
    )
    if result.warnings:
        for warning in result.warnings:
            print(f"WARNING: {warning}")
    if not result.is_valid:
        raise SystemExit(f"Validation failed: {result.errors}")

    output_path = save_processed_data(df, Path(args.output))
    reference_path = Path(
        monitor_cfg.get("reference_data_path", "data/processed/reference.parquet")
    )
    save_processed_data(df, reference_path)

    print(f"Ingestion complete: {len(df)} rows")
    print(f"  Processed data: {output_path}")
    print(f"  Reference data: {reference_path}")
    print(f"  Churn rate: {result.stats.get('target_distribution', {})}")


if __name__ == "__main__":
    main()
