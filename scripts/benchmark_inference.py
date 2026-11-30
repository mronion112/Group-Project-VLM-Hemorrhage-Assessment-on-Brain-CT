#!/usr/bin/env python3
"""Helpers that build and read a block inference benchmark run."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

BLOCK_NAME_RE = re.compile(r"^block-[a-z0-9]+(?:-[a-z0-9]+)*$")
RUNNER_RELATIVE = Path("scripts") / "run_benchmark.py"


def validate_block_name(block: str) -> str:
    """Return the block name after checking it is a plain directory name."""
    if not BLOCK_NAME_RE.match(block):
        raise ValueError(f"invalid block name: {block}")
    return block


def runner_path(repo_root: Path, block: str) -> Path:
    """Return the benchmark runner path for one block."""
    return repo_root / "blocks" / validate_block_name(block) / RUNNER_RELATIVE


def build_runner_command(
    *,
    repo_root: Path,
    block: str,
    split: str,
    data_root: Path,
    weights_dir: Path,
    output_dir: Path,
    commit: str,
) -> list[str]:
    """Return the argv for a block benchmark runner."""
    runner = runner_path(repo_root, block)
    if not runner.is_file():
        raise FileNotFoundError(f"block {block} has no benchmark runner: {runner}")
    return [
        sys.executable,
        str(runner),
        "--split",
        split,
        "--data-root",
        str(data_root),
        "--weights-dir",
        str(weights_dir),
        "--output-dir",
        str(output_dir),
        "--commit",
        commit,
    ]


def read_run_report(output_dir: Path) -> tuple[dict, Path]:
    """Return the single run report written to output_dir."""
    reports = sorted(output_dir.glob("*.json"))
    if not reports:
        raise ValueError(f"no run report in {output_dir}")
    if len(reports) > 1:
        raise ValueError(f"expected one run report in {output_dir}, found {len(reports)}")
    report_path = reports[0]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("run report must be a JSON object")
    if report.get("run_id") != report_path.stem:
        raise ValueError("run report file name does not match run_id")
    return report, report_path
