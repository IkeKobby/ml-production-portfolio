#!/usr/bin/env python3
"""Ingest item metadata."""

import argparse

from src.data.ingest import load_items, save_items
from src.data.validate import validate_items
from src.utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/sample/items.json")
    parser.add_argument("--output", default="data/processed/items.json")
    args = parser.parse_args()
    setup_logging()
    df = load_items(args.input)
    result = validate_items(df)
    if not result.is_valid:
        raise SystemExit(result.errors)
    save_items(df, args.output)
    print(f"Ingested {len(df)} items")


if __name__ == "__main__":
    main()
