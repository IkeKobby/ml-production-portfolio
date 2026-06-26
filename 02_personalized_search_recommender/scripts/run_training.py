#!/usr/bin/env python3
"""Train ranking model (placeholder)."""

import argparse

from src.training.train import train_ranker
from src.utils.config import load_config
from src.utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    setup_logging()
    config = load_config(args.config)
    result = train_ranker(None, config)
    print(result)


if __name__ == "__main__":
    main()
