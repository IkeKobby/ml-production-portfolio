#!/usr/bin/env python3
"""Run recommender monitoring checks."""

import argparse

from src.monitoring.performance import monitor_engagement, monitor_search_latency
from src.utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    setup_logging()
    latency = monitor_search_latency([45.0, 62.0, 88.0, 120.0, 55.0])
    engagement = monitor_engagement(
        [
            {"event_type": "impression"},
            {"event_type": "click"},
            {"event_type": "impression"},
        ]
    )
    print({"latency": latency, "engagement": engagement})


if __name__ == "__main__":
    main()
