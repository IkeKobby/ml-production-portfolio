#!/usr/bin/env python3
"""Run model evaluation pipeline."""

from __future__ import annotations

import argparse

import joblib

from src.data.ingest import load_raw_data
from src.evaluation.evaluate import evaluate_model
from src.evaluation.reports import generate_evaluation_report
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
    input_path = args.input or data_cfg.get("sample_path", "data/sample/sample_churn.csv")

    df = load_raw_data(input_path)
    pipeline = joblib.load(args.model)
    results = evaluate_model(pipeline, df, config)
    report_path = generate_evaluation_report(
        results,
        output_dir=config.get("evaluation", {}).get("report_dir", "reports/model_reports"),
    )
    print(f"Evaluation complete | report={report_path}")


if __name__ == "__main__":
    main()
