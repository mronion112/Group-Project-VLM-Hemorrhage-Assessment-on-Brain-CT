#!/usr/bin/env python3
"""List blocks that ship a CI requirements file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def discover_blocks(blocks_root: Path) -> list[str]:
    """Return block directory names with a requirements-ci.txt file."""
    return sorted(path.parent.name for path in blocks_root.glob("*/requirements-ci.txt") if path.is_file())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List blocks that provide a CI environment.")
    parser.add_argument("--blocks-root", type=Path, default=ROOT / "blocks")
    args = parser.parse_args(argv)
    print(json.dumps(discover_blocks(args.blocks_root)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
