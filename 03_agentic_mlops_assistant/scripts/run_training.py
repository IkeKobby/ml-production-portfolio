#!/usr/bin/env python3
from src.training.train import train_policy_weights
from src.utils.logging import setup_logging


def main() -> None:
    setup_logging()
    print(train_policy_weights())


if __name__ == "__main__":
    main()
