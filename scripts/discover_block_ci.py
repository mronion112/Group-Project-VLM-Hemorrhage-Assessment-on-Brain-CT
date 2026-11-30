#!/usr/bin/env python3
"""List blocks that ship a CI requirements file and reject blocks with Python but no CI environment."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CI_FILE = "requirements-ci.txt"
IGNORED_DIR_NAMES = frozenset({"__pycache__", "venv", "node_modules"})
IGNORED_DIR_PREFIXES = (".", "_")


def discover_blocks(blocks_root: Path) -> list[str]:
    """Return block directory names with a requirements-ci.txt file."""
    return sorted(path.parent.name for path in blocks_root.glob(f"*/{CI_FILE}") if path.is_file())


def contains_python(block_root: Path) -> bool:
    """Report whether a block directory holds Python source outside ignored trees."""
    for _root, dirs, files in os.walk(block_root):
        dirs[:] = [
            name
            for name in sorted(dirs)
            if name not in IGNORED_DIR_NAMES and not name.startswith(IGNORED_DIR_PREFIXES)
        ]
        if any(name.endswith(".py") for name in files):
            return True
    return False


def blocks_with_python(blocks_root: Path) -> list[str]:
    """Return block directory names that contain Python source."""
    return sorted(block.name for block in blocks_root.iterdir() if block.is_dir() and contains_python(block))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List blocks that provide a CI environment.")
    parser.add_argument("--blocks-root", type=Path, default=ROOT / "blocks")
    args = parser.parse_args(argv)

    blocks = discover_blocks(args.blocks_root)
    print(json.dumps(blocks))

    missing = sorted(set(blocks_with_python(args.blocks_root)) - set(blocks))
    for name in missing:
        print(
            f"blocks/{name}: Python code requires blocks/{name}/{CI_FILE}",
            file=sys.stderr,
        )
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
