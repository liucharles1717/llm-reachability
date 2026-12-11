#!/usr/bin/env python3
"""Recompute a summary from checkpointed per-generation reward scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llm_reachability.summary import summarize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()
    scores_path = args.result_dir / "scores.jsonl"
    records = [json.loads(line) for line in scores_path.read_text(encoding="utf-8").splitlines()]
    summary = summarize(records)
    (args.result_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
