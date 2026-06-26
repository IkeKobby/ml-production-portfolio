#!/usr/bin/env python3
"""Run model evaluation pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib

from src.data.ingest import load_dataset
from src.evaluation.evaluate import evaluate_model
from src.evaluation.reports import generate_evaluation_report
from src.training.registry import load_model_metadata
from src.utils.config import load_config
from src.utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained model")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", default="models/champion/model.joblib")
    parser.add_argument("--input", default=None)
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)
    data_cfg = config.get("data", {})
    processed_default = (
        Path(data_cfg.get("processed_path", "data/processed")) / "churn_train.parquet"
    )
    input_path = args.input or str(processed_default)

    if not Path(args.model).exists():
        raise SystemExit(
            f"Model not found at {args.model}. Run `python scripts/run_training.py` first."
        )

    df = load_dataset(
        input_path,
        generate_if_missing=True,
        n_rows=data_cfg.get("generator", {}).get("n_rows", 2000),
        random_seed=config.get("project", {}).get("random_seed", 42),
    )
    pipeline = joblib.load(args.model)
    metadata = load_model_metadata(Path(args.model).parent) or {}

    results = evaluate_model(pipeline, df, config)
    report_path = generate_evaluation_report(
        results,
        output_dir=config.get("evaluation", {}).get("report_dir", "reports/model_reports"),
        metadata=metadata,
    )

    overall = results["overall"]
    print("Evaluation complete")
    print(f"  Report: {report_path}")
    print(f"  ROC-AUC: {overall.get('roc_auc', 'n/a')}")
    print(f"  F1: {overall.get('f1', 'n/a')}")
    print(f"  Accuracy: {overall.get('accuracy', 'n/a')}")


if __name__ == "__main__":
    main()
