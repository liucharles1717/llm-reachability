#!/usr/bin/env python3
"""Refresh aggregate artifacts whenever the experiment queue completes a run."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    root = Path("results/full")
    last_count = -1
    while True:
        summaries = list(root.glob("seed-*_layer-*/summary.json"))
        if len(summaries) != last_count:
            subprocess.run(
                [sys.executable, "scripts/aggregate_results.py", str(root)], check=True
            )
            last_count = len(summaries)
        status_path = root / "queue_status.json"
        if status_path.exists():
            state = json.loads(status_path.read_text(encoding="utf-8")).get("state")
            if state in {"complete", "failed"}:
                break
        time.sleep(60)


if __name__ == "__main__":
    main()
