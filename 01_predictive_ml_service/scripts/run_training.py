#!/usr/bin/env python3
"""Run model training pipeline."""

from __future__ import annotations

import argparse

from src.data.ingest import load_raw_data
from src.training.registry import register_model
from src.training.train import save_model, train_model
from src.utils.config import load_config
from src.utils.logging import setup_logging
from src.utils.paths import ensure_dirs


def main() -> None:
    parser = argparse.ArgumentParser(description="Train predictive model")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--input", default=None)
    parser.add_argument("--output", default="models/champion/model.joblib")
    args = parser.parse_args()

    setup_logging()
    ensure_dirs()
    config = load_config(args.config)
    data_cfg = config.get("data", {})
    input_path = args.input or data_cfg.get("sample_path", "data/sample/sample_churn.csv")

    df = load_raw_data(input_path)
    pipeline, metadata = train_model(df, config)
    save_model(pipeline, args.output)

    registry_cfg = config.get("registry", {})
    register_model(
        args.output,
        model_name=registry_cfg.get("model_name", "churn_predictor"),
        metadata=metadata,
        backend=registry_cfg.get("backend", "local"),
    )
    print(f"Training complete | test_acc={metadata.get('test_score'):.4f}")


if __name__ == "__main__":
    main()
