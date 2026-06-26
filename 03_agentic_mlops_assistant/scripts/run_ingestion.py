#!/usr/bin/env python3
import argparse

from src.utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default="reports/model_reports")
    args = parser.parse_args()
    setup_logging()
    print(f"Ingest artifacts from {args.path} (placeholder)")


if __name__ == "__main__":
    main()
