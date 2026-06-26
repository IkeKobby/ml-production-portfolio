#!/usr/bin/env python3
"""Run offline recommender evaluation."""

import argparse

from src.evaluation.evaluate import evaluate_recommender
from src.evaluation.reports import generate_evaluation_report
from src.utils.config import load_config
from src.utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    setup_logging()
    config = load_config(args.config)
    # Placeholder query set
    queries = [
        {
            "relevant_items": ["paper_001", "repo_001"],
            "retrieved_items": ["paper_001", "job_001", "repo_001", "course_001"],
        }
    ]
    results = evaluate_recommender(
        queries, k_values=config.get("evaluation", {}).get("k_values", [5, 10])
    )
    path = generate_evaluation_report(results)
    print(f"Evaluation report: {path}")


if __name__ == "__main__":
    main()
