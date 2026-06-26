#!/usr/bin/env python3
"""Run monitoring checks (drift + performance)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data.ingest import load_raw_data
from src.monitoring.drift import detect_data_drift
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
    sample_path = config.get("data", {}).get("sample_path", "data/sample/sample_churn.csv")

    reference_path = args.reference or monitor_cfg.get("reference_data_path", sample_path)
    current_path = args.current or sample_path

    if Path(reference_path).exists():
        if reference_path.endswith(".csv"):
            ref_df = load_raw_data(reference_path)
        else:
            ref_df = pd.read_parquet(reference_path)
    else:
        ref_df = load_raw_data(sample_path)

    cur_df = load_raw_data(current_path)
    drift_threshold = monitor_cfg.get("drift_threshold", 0.1)
    drift_report = detect_data_drift(ref_df, cur_df, threshold=drift_threshold)

    output_dir = Path("reports/monitoring_reports")
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    report_path = output_dir / f"monitoring_{timestamp}.json"
    with report_path.open("w") as f:
        json.dump({"drift": drift_report}, f, indent=2)

    drift_detected = drift_report["drift_detected"]
    print(f"Monitoring complete | drift_detected={drift_detected} | report={report_path}")


if __name__ == "__main__":
    main()
