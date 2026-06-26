#!/usr/bin/env python3
"""Run monitoring checks (drift + performance placeholders)."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.ingest import load_dataset, load_raw_data
from src.monitoring.performance import generate_monitoring_report
from src.utils.config import load_config
from src.utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Run monitoring checks")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--reference", default=None)
    parser.add_argument("--current", default=None)
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)
    monitor_cfg = config.get("monitoring", {})
    data_cfg = config.get("data", {})
    processed_default = (
        Path(data_cfg.get("processed_path", "data/processed")) / "churn_train.parquet"
    )

    reference_path = args.reference or monitor_cfg.get(
        "reference_data_path", "data/processed/reference.parquet"
    )
    current_path = args.current or str(processed_default)

    if Path(reference_path).exists():
        ref_df = (
            load_raw_data(reference_path)
            if str(reference_path).endswith(".csv")
            else load_dataset(reference_path, generate_if_missing=False)
        )
    else:
        ref_df = load_dataset(
            str(processed_default),
            generate_if_missing=True,
            n_rows=data_cfg.get("generator", {}).get("n_rows", 2000),
            random_seed=config.get("project", {}).get("random_seed", 42),
        )

    cur_df = load_dataset(
        current_path,
        generate_if_missing=True,
        n_rows=data_cfg.get("generator", {}).get("n_rows", 2000),
        random_seed=config.get("project", {}).get("random_seed", 42) + 1,
    )

    report_path = generate_monitoring_report(
        ref_df,
        cur_df,
        drift_threshold=monitor_cfg.get("drift_threshold", 0.1),
        output_dir=monitor_cfg.get("report_dir", "reports/monitoring_reports"),
    )

    print("Monitoring complete")
    print(f"  Report: {report_path}")
    print(f"  Reference rows: {len(ref_df)}")
    print(f"  Current rows: {len(cur_df)}")


if __name__ == "__main__":
    main()
