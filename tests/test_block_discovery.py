"""Tests for block CI discovery."""

from __future__ import annotations

import json
from pathlib import Path

import discover_block_ci


def make_block(root: Path, name: str, *, with_ci: bool = False, with_python: bool = False) -> None:
    """Create a block directory with optional CI file and Python source."""
    block = root / name
    block.mkdir()
    if with_ci:
        (block / "requirements-ci.txt").write_text("pytest\n", encoding="utf-8")
    if with_python:
        source = block / "src"
        source.mkdir()
        (source / "module.py").write_text("VALUE = 1\n", encoding="utf-8")


def test_empty_root_returns_empty_list(tmp_path: Path) -> None:
    assert discover_block_ci.discover_blocks(tmp_path) == []
    assert discover_block_ci.blocks_with_python(tmp_path) == []


def test_block_with_requirements_is_listed(tmp_path: Path) -> None:
    make_block(tmp_path, "block-03-deep-learning", with_ci=True, with_python=True)
    assert discover_block_ci.discover_blocks(tmp_path) == ["block-03-deep-learning"]
    assert discover_block_ci.blocks_with_python(tmp_path) == ["block-03-deep-learning"]


def test_blocks_are_sorted_and_directory_entries_ignored(tmp_path: Path) -> None:
    make_block(tmp_path, "block-02-preprocessing", with_ci=True)
    make_block(tmp_path, "block-01-dataset-split", with_ci=True)
    (tmp_path / "block-04-volume").mkdir()
    (tmp_path / "block-04-volume" / "requirements-ci.txt").mkdir()
    assert discover_block_ci.discover_blocks(tmp_path) == [
        "block-01-dataset-split",
        "block-02-preprocessing",
    ]


def test_python_block_without_ci_file_fails(tmp_path: Path, capsys) -> None:
    make_block(tmp_path, "block-03-deep-learning", with_python=True)
    exit_code = discover_block_ci.main(["--blocks-root", str(tmp_path)])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "block-03-deep-learning/requirements-ci.txt" in captured.err
    assert json.loads(captured.out) == []


def test_docs_only_block_does_not_require_ci_file(tmp_path: Path, capsys) -> None:
    block = tmp_path / "block-01-dataset-split"
    block.mkdir()
    (block / "Guide.md").write_text("# Guide\n", encoding="utf-8")
    exit_code = discover_block_ci.main(["--blocks-root", str(tmp_path)])
    assert exit_code == 0
    assert json.loads(capsys.readouterr().out) == []


def test_python_block_with_ci_file_passes(tmp_path: Path, capsys) -> None:
    make_block(tmp_path, "block-03-deep-learning", with_ci=True, with_python=True)
    exit_code = discover_block_ci.main(["--blocks-root", str(tmp_path)])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert json.loads(captured.out) == ["block-03-deep-learning"]
    assert captured.err == ""


def test_hidden_and_cache_directories_are_ignored(tmp_path: Path) -> None:
    block = tmp_path / "block-05-vlm"
    block.mkdir()
    for name in (".venv", "__pycache__", "_ref"):
        nested = block / name
        nested.mkdir()
        (nested / "helper.py").write_text("VALUE = 1\n", encoding="utf-8")
    assert discover_block_ci.blocks_with_python(tmp_path) == []
