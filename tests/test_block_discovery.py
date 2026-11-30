"""Tests for block CI discovery."""

from __future__ import annotations

from pathlib import Path

import discover_block_ci


def test_no_blocks_returns_empty_list(tmp_path: Path) -> None:
    (tmp_path / "block-01").mkdir()
    assert discover_block_ci.discover_blocks(tmp_path) == []


def test_block_with_requirements_is_listed(tmp_path: Path) -> None:
    block = tmp_path / "block-03-deep-learning"
    block.mkdir()
    (block / "requirements-ci.txt").write_text("pytest\n", encoding="utf-8")
    assert discover_block_ci.discover_blocks(tmp_path) == ["block-03-deep-learning"]


def test_blocks_are_sorted_and_directory_entries_ignored(tmp_path: Path) -> None:
    for name in ("block-02-preprocessing", "block-01-dataset-split"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "requirements-ci.txt").write_text("pytest\n", encoding="utf-8")
    (tmp_path / "block-04-volume").mkdir()
    (tmp_path / "block-04-volume" / "requirements-ci.txt").mkdir()
    assert discover_block_ci.discover_blocks(tmp_path) == [
        "block-01-dataset-split",
        "block-02-preprocessing",
    ]
