"""Agent evaluation reports."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def generate_agent_report(
    results: dict[str, Any], output_dir: str = "reports/model_reports"
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"agent_eval_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
    with path.open("w") as f:
        json.dump(results, f, indent=2)
    return path
