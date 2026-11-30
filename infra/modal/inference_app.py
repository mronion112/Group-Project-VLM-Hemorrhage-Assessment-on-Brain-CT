"""Modal app that runs one block inference benchmark and returns its run report."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BLOCK = "block-03-deep-learning"
BLOCK = os.environ.get("BENCHMARK_BLOCK", DEFAULT_BLOCK)
IGNORED_PATHS = [
    ".git",
    ".note.ai",
    ".venv",
    "venv",
    "**/__pycache__",
    "**/*.pyc",
    ".pytest_cache",
    ".ruff_cache",
    "**/*.nii",
    "**/*.nii.gz",
    "**/*.dcm",
    "**/*.npz",
    "**/*.pth",
    "**/*.pt",
]


def build_image(block: str) -> modal.Image:
    """Return the inference image for one block."""
    image = modal.Image.debian_slim(python_version="3.12").pip_install_from_requirements(
        str(REPO_ROOT / "requirements-ci.txt")
    )
    block_requirements = REPO_ROOT / "blocks" / block / "requirements-ci.txt"
    if block_requirements.is_file():
        image = image.pip_install_from_requirements(str(block_requirements))
    return image.add_local_dir(str(REPO_ROOT), remote_path="/repo", copy=True, ignore=IGNORED_PATHS)


IMAGE = build_image(BLOCK)
DATA_VOLUME = modal.Volume.from_name("ich-benchmark-data", create_if_missing=True)
WEIGHTS_VOLUME = modal.Volume.from_name("ich-benchmark-weights", create_if_missing=True)

app = modal.App("ich-benchmark-inference")


@app.function(
    image=IMAGE,
    volumes={"/data": DATA_VOLUME, "/weights": WEIGHTS_VOLUME},
    cpu=4.0,
    memory=8192,
    timeout=3600,
)
def run_inference(block: str, split: str, commit: str) -> dict:
    """Run the block benchmark runner and return the validated run report."""
    sys.path.insert(0, "/repo/scripts")
    from benchmark_inference import build_runner_command, read_run_report

    output_dir = Path("/tmp/benchmark-run")
    output_dir.mkdir(parents=True, exist_ok=True)
    command = build_runner_command(
        repo_root=Path("/repo"),
        block=block,
        split=split,
        data_root=Path("/data"),
        weights_dir=Path("/weights"),
        output_dir=output_dir,
        commit=commit,
    )
    print("running:", " ".join(command))
    subprocess.run(command, cwd="/repo", check=True)

    report, report_path = read_run_report(output_dir)
    subprocess.run(
        [sys.executable, "/repo/scripts/check_benchmark_reports.py", "--run", str(report_path)],
        cwd="/repo",
        check=True,
    )
    return report


@app.local_entrypoint()
def main(
    block: str = BLOCK,
    split: str = "test",
    commit: str = "",
    gpu: str = "cpu",
    output: str = "benchmark-run",
) -> None:
    """Run one inference benchmark and write the report to the output directory."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from benchmark_inference import validate_block_name

    validate_block_name(block)
    block_requirements = REPO_ROOT / "blocks" / block / "requirements-ci.txt"
    if not block_requirements.is_file():
        raise SystemExit(f"block {block} has no {block_requirements.relative_to(REPO_ROOT)}")

    resolved_commit = commit or subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    function = run_inference.with_options(gpu="T4") if gpu == "t4" else run_inference
    report = function.remote(block, split, resolved_commit)

    run_id = report.get("run_id") if isinstance(report, dict) else None
    if not isinstance(run_id, str) or not run_id:
        raise SystemExit("run report has no run_id")

    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"{run_id}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {report_path}")
