#!/usr/bin/env python3
from src.evaluation.evaluate import evaluate_agent
from src.utils.logging import setup_logging


def main() -> None:
    setup_logging()
    result = evaluate_agent(["promote", "investigate"], ["promote", "retrain"])
    print(result)


if __name__ == "__main__":
    main()
