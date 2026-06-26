#!/usr/bin/env python3
from src.monitoring.performance import monitor_decision_latency
from src.utils.logging import setup_logging


def main() -> None:
    setup_logging()
    print(monitor_decision_latency([120.0, 95.0, 200.0]))


if __name__ == "__main__":
    main()
