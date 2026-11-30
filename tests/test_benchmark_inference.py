"""Tests for the inference benchmark runner contract."""

from __future__ import annotations

import json
from pathlib import Path

import benchmark_inference
import pytest


def make_runner(root: Path, block: str = "block-03-deep-learning") -> Path:
    """Create a fake block runner and return its path."""
    runner = root / "blocks" / block / "scripts" / "run_benchmark.py"
    runner.parent.mkdir(parents=True)
    runner.write_text("raise SystemExit(0)\n", encoding="utf-8")
    return runner


def test_valid_block_name_is_returned() -> None:
    assert benchmark_inference.validate_block_name("block-03-deep-learning") == "block-03-deep-learning"


@pytest.mark.parametrize("block", ["../block-03", "block 03", "other", "", "block-03/../x"])
def test_invalid_block_name_is_rejected(block: str) -> None:
    with pytest.raises(ValueError, match="invalid block name"):
        benchmark_inference.validate_block_name(block)


def test_build_command_uses_contract_arguments(tmp_path: Path) -> None:
    runner = make_runner(tmp_path)
    command = benchmark_inference.build_runner_command(
        repo_root=tmp_path,
        block="block-03-deep-learning",
        split="test",
        data_root=Path("/data"),
        weights_dir=Path("/weights"),
        output_dir=Path("/tmp/run"),
        commit="abc1234",
    )
    assert command[1] == str(runner)
    assert command[2:] == [
        "--split",
        "test",
        "--data-root",
        "/data",
        "--weights-dir",
        "/weights",
        "--output-dir",
        "/tmp/run",
        "--commit",
        "abc1234",
    ]


def test_build_command_requires_runner(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no benchmark runner"):
        benchmark_inference.build_runner_command(
            repo_root=tmp_path,
            block="block-03-deep-learning",
            split="test",
            data_root=Path("/data"),
            weights_dir=Path("/weights"),
            output_dir=Path("/tmp/run"),
            commit="abc1234",
        )


def test_read_report_requires_a_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no run report"):
        benchmark_inference.read_run_report(tmp_path)


def test_read_report_rejects_multiple_files(tmp_path: Path) -> None:
    for name in ("block3-20261130-a", "block3-20261130-b"):
        (tmp_path / f"{name}.json").write_text(json.dumps({"run_id": name}), encoding="utf-8")
    with pytest.raises(ValueError, match="expected one run report"):
        benchmark_inference.read_run_report(tmp_path)


def test_read_report_requires_matching_file_name(tmp_path: Path) -> None:
    (tmp_path / "block3-20261130-run.json").write_text(json.dumps({"run_id": "other"}), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match run_id"):
        benchmark_inference.read_run_report(tmp_path)


def test_read_report_rejects_non_object(tmp_path: Path) -> None:
    (tmp_path / "block3-20261130-run.json").write_text("[1]", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a JSON object"):
        benchmark_inference.read_run_report(tmp_path)


def test_read_report_returns_document_and_path(tmp_path: Path) -> None:
    name = "block3-20261130-run"
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"run_id": name}), encoding="utf-8")
    report, report_path = benchmark_inference.read_run_report(tmp_path)
    assert report == {"run_id": name}
    assert report_path == path
