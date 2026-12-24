"""
Benchmark report accessor.
Reads verified metrics from benchmark_report.json written by the real MRI
training, calibration, and held-out test evaluation pipeline.
NEVER fabricates hardcoded numbers.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict

REPORT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "benchmark_report.json"))


def run(report_path: str = REPORT_PATH) -> Dict[str, Any]:
    """Load and return the verified benchmark report JSON."""
    if not os.path.exists(report_path):
        raise FileNotFoundError(
            f"Benchmark report not found at {report_path}. "
            "Run backend/training/train_and_calibrate_mri.py to generate real held-out metrics."
        )
    with open(report_path, "r", encoding="utf-8") as f:
        metrics: Dict[str, Any] = json.load(f)
    return metrics


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
