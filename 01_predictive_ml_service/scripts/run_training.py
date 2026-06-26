#!/usr/bin/env python3
"""Run model training pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.ingest import load_dataset
from src.training.registry import register_model
from src.training.train import save_model, train_and_select_best
from src.utils.config import load_config
from src.utils.logging import setup_logging
from src.utils.paths import ensure_dirs


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and select best baseline model")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--input", default=None)
    parser.add_argument("--output", default="models/champion/model.joblib")
    args = parser.parse_args()

    setup_logging()
    ensure_dirs()
    config = load_config(args.config)
    data_cfg = config.get("data", {})
    processed_default = (
        Path(data_cfg.get("processed_path", "data/processed")) / "churn_train.parquet"
    )
    input_path = args.input or str(processed_default)

    df = load_dataset(
        input_path,
        generate_if_missing=True,
        n_rows=data_cfg.get("generator", {}).get("n_rows", 2000),
        random_seed=config.get("project", {}).get("random_seed", 42),
    )
    print(f"Training on {len(df)} rows from {input_path}")

    pipeline, metadata = train_and_select_best(df, config)
    save_model(pipeline, args.output)

    registry_cfg = config.get("registry", {})
    champion_path = register_model(
        args.output,
        model_name=registry_cfg.get("model_name", "churn_predictor"),
        metadata=metadata,
        backend=registry_cfg.get("backend", "local"),
    )

    val_metrics = metadata["metrics"]["validation"]
    print("Training complete")
    print(f"  Champion model: {metadata['model_name']}")
    print(f"  Model path: {champion_path}")
    print(f"  Validation ROC-AUC: {val_metrics.get('roc_auc', 'n/a'):.4f}")
    print(f"  Validation F1: {val_metrics.get('f1', 'n/a'):.4f}")
    print("  Model comparison:")
    for row in metadata.get("comparison", []):
        print(f"    - {row['model_name']}: ROC-AUC={row.get('roc_auc', 'n/a')}")


if __name__ == "__main__":
    main()
