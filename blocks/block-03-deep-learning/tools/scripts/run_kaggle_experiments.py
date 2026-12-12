#!/usr/bin/env python3
"""Automate sequential Block 3 Kaggle experiments, zip downloads, and benchmarking."""

from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BLOCK3_ROOT = Path(__file__).resolve().parent.parent.parent
NOTEBOOKS_DIR = BLOCK3_ROOT / "notebooks"
EXPERIMENTS_DIR = BLOCK3_ROOT / "results" / "experiments"
AGGREGATOR_SCRIPT = BLOCK3_ROOT / "scripts" / "aggregate_benchmark_report.py"

DEFAULT_USERNAME = "hoangvm26"
DEFAULT_DATA_KERNEL = "hoangvm26/vlm-ha-1-data-pre-processing"


@dataclass(frozen=True)
class ExperimentSpec:
    """Definition of one modular Block 3 ablation run on Kaggle."""

    name: str
    suite: str
    notebook_file: str
    description: str
    overrides: dict[str, Any]


EXPERIMENTS: tuple[ExperimentSpec, ...] = (
    ExperimentSpec(
        name="cls_resnet34_stage1_only",
        suite="cls",
        notebook_file="02_Block3_Classification.ipynb",
        description="ResNet-34 2.5D Stage 1 only (ablation without Stage 2 Bi-GRU)",
        overrides={
            "EXPERIMENT_NAME": "cls_resnet34_stage1_only",
            "BACKBONE": "resnet34",
            "USE_STAGE2_SEQ": False,
            "NUM_EPOCHS_STAGE1": 15,
            "BATCH_SIZE": 16,
        },
    ),
    ExperimentSpec(
        name="cls_densenet121_seq",
        suite="cls",
        notebook_file="02_Block3_Classification.ipynb",
        description="DenseNet-121 2.5D + SeuTao Bi-GRU/DilatedConv1D Stage 2",
        overrides={
            "EXPERIMENT_NAME": "cls_densenet121_seq",
            "BACKBONE": "densenet121",
            "USE_STAGE2_SEQ": True,
            "NUM_EPOCHS_STAGE1": 15,
            "NUM_EPOCHS_STAGE2": 40,
            "BATCH_SIZE": 16,
        },
    ),
    ExperimentSpec(
        name="cls_convnext_tiny_seq",
        suite="cls",
        notebook_file="02_Block3_Classification.ipynb",
        description="ConvNeXt-Tiny 2.5D + SeuTao Bi-GRU/DilatedConv1D Stage 2",
        overrides={
            "EXPERIMENT_NAME": "cls_convnext_tiny_seq",
            "BACKBONE": "convnext_tiny",
            "USE_STAGE2_SEQ": True,
            "NUM_EPOCHS_STAGE1": 15,
            "NUM_EPOCHS_STAGE2": 40,
            "BATCH_SIZE": 16,
        },
    ),
    ExperimentSpec(
        name="cls_efficientnet_b0_seq",
        suite="cls",
        notebook_file="02_Block3_Classification.ipynb",
        description="EfficientNet-B0 2.5D + SeuTao Bi-GRU/DilatedConv1D Stage 2",
        overrides={
            "EXPERIMENT_NAME": "cls_efficientnet_b0_seq",
            "BACKBONE": "efficientnet_b0",
            "USE_STAGE2_SEQ": True,
            "NUM_EPOCHS_STAGE1": 15,
            "NUM_EPOCHS_STAGE2": 40,
            "BATCH_SIZE": 16,
        },
    ),
    ExperimentSpec(
        name="seg_segresnetds_2d_6cls",
        suite="seg2d",
        notebook_file="03_Block3_Segmentation.ipynb",
        description="SegResNetDS single-slice 2D (3ch) 6-class ablation",
        overrides={
            "EXPERIMENT_NAME": "seg_segresnetds_2d_6cls",
            "SLICE_MODE": "2d",
            "ARCH": "segresnetds",
            "LOSS_TYPE": "dice_ce",
            "NUM_EPOCHS": 50,
            "BATCH_SIZE": 16,
        },
    ),
    ExperimentSpec(
        name="seg_unet_25d_6cls",
        suite="seg2d",
        notebook_file="03_Block3_Segmentation.ipynb",
        description="MONAI UNet 2.5D (9ch) 6-class baseline",
        overrides={
            "EXPERIMENT_NAME": "seg_unet_25d_6cls",
            "SLICE_MODE": "2.5d",
            "ARCH": "unet",
            "LOSS_TYPE": "dice_ce",
            "NUM_EPOCHS": 50,
            "BATCH_SIZE": 16,
        },
    ),
    ExperimentSpec(
        name="seg_attention_unet_25d_6cls",
        suite="seg2d",
        notebook_file="03_Block3_Segmentation.ipynb",
        description="MONAI Attention U-Net 2.5D (9ch) 6-class baseline",
        overrides={
            "EXPERIMENT_NAME": "seg_attention_unet_25d_6cls",
            "SLICE_MODE": "2.5d",
            "ARCH": "attention_unet",
            "LOSS_TYPE": "dice_ce",
            "NUM_EPOCHS": 50,
            "BATCH_SIZE": 16,
        },
    ),
    ExperimentSpec(
        name="seg_swinunetr_25d_6cls",
        suite="seg2d",
        notebook_file="03_Block3_Segmentation.ipynb",
        description="MONAI SwinUNETR 2.5D (9ch) 6-class Transformer baseline",
        overrides={
            "EXPERIMENT_NAME": "seg_swinunetr_25d_6cls",
            "SLICE_MODE": "2.5d",
            "ARCH": "swinunetr",
            "LOSS_TYPE": "dice_ce",
            "NUM_EPOCHS": 50,
            "BATCH_SIZE": 8,
        },
    ),
    ExperimentSpec(
        name="seg_segresnetds_25d_focal_6cls",
        suite="seg2d",
        notebook_file="03_Block3_Segmentation.ipynb",
        description="SegResNetDS 2.5D with DiceFocalLoss ablation",
        overrides={
            "EXPERIMENT_NAME": "seg_segresnetds_25d_focal_6cls",
            "SLICE_MODE": "2.5d",
            "ARCH": "segresnetds",
            "LOSS_TYPE": "dice_focal",
            "NUM_EPOCHS": 50,
            "BATCH_SIZE": 16,
        },
    ),
    ExperimentSpec(
        name="seg3d_segresnet3d_6cls",
        suite="seg3d",
        notebook_file="03b_Block3_Segmentation_3D.ipynb",
        description="MONAI SegResNet 3D volumetric 6-class ablation",
        overrides={
            "EXPERIMENT_NAME": "seg3d_segresnet3d_6cls",
            "ARCH_3D": "segresnet3d",
            "LOSS_TYPE": "dice_ce",
            "NUM_EPOCHS": 50,
            "BATCH_SIZE": 2,
        },
    ),
    ExperimentSpec(
        name="seg3d_swinunetr3d_6cls",
        suite="seg3d",
        notebook_file="03b_Block3_Segmentation_3D.ipynb",
        description="MONAI SwinUNETR 3D volumetric 6-class ablation",
        overrides={
            "EXPERIMENT_NAME": "seg3d_swinunetr3d_6cls",
            "ARCH_3D": "swinunetr3d",
            "LOSS_TYPE": "dice_ce",
            "NUM_EPOCHS": 50,
            "BATCH_SIZE": 2,
        },
    ),
)

EXPERIMENT_MAP = {spec.name: spec for spec in EXPERIMENTS}


def resolve_kaggle_cmd() -> list[str]:
    """Return the CLI prefix to invoke the Kaggle CLI without global install assumptions."""
    kaggle_bin = shutil.which("kaggle")
    if kaggle_bin:
        return [kaggle_bin]
    if shutil.which("uv"):
        return ["uv", "run", "--with", "kaggle", "kaggle"]
    return [sys.executable, "-m", "kaggle.cli"]


def check_kaggle_auth() -> tuple[bool, str]:
    """Verify whether Kaggle API credentials exist in standard locations or env vars."""
    token_file = Path.home() / ".kaggle" / "kaggle.json"
    if token_file.is_file():
        try:
            payload = json.loads(token_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return False, f"File {token_file} bi loi JSON: {exc}"
        if payload.get("username") and payload.get("key"):
            return True, f"Da xac thuc qua {token_file} (user={payload['username']})."
        return False, f"File {token_file} thieu truong 'username' hoac 'key'."

    if os.environ.get("KAGGLE_API_TOKEN"):
        return True, "Da xac thuc qua bien moi truong KAGGLE_API_TOKEN."
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True, (
            f"Da xac thuc qua bien moi truong (KAGGLE_USERNAME={os.environ['KAGGLE_USERNAME']})."
        )

    return False, (
        "Chua tim thay Kaggle API token (~/.kaggle/kaggle.json).\n"
        "Cach cai dat trong 30 giay:\n"
        "  1. Vao https://www.kaggle.com/settings -> API -> Create New Token (tai ve kaggle.json).\n"
        "  2. Chay lenh: mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json && chmod 600 ~/.kaggle/kaggle.json\n"
        "  3. Kiem tra lai: python3 blocks/block-03-deep-learning/scripts/run_kaggle_experiments.py --check-auth"
    )


def _format_py_literal(value: Any) -> str:
    """Format a Python literal cleanly for notebook source injection."""
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    return repr(value)


def _strip_notebook_magics(source: str) -> str:
    """Remove IPython !bang lines before running ast.parse validation."""
    lines = []
    for line in source.splitlines():
        if line.lstrip().startswith("!"):
            lines.append("# " + line)
        else:
            lines.append(line)
    return "\n".join(lines)


def patch_notebook_config(nb_dict: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Return a deep-copied notebook with config constants updated and AST-verified."""
    patched = copy.deepcopy(nb_dict)
    cells = patched.get("cells", [])
    target_idx = None
    for idx, cell in enumerate(cells):
        if cell.get("cell_type") == "code":
            joined = "".join(cell.get("source", []))
            if "EXPERIMENT_NAME =" in joined:
                target_idx = idx
                break
    if target_idx is None:
        raise ValueError("Could not find config cell containing 'EXPERIMENT_NAME ='")

    raw_src = "".join(cells[target_idx].get("source", []))
    lines = raw_src.splitlines(keepends=True)
    matched: set[str] = set()
    new_lines: list[str] = []

    assign_re = re.compile(r"^([A-Z0-9_]+)\s*=\s*([^#\r\n]*?)(\s*#.*)?(\r?\n)?$")
    for line in lines:
        match = assign_re.match(line)
        if match and match.group(1) in overrides:
            key = match.group(1)
            comment = match.group(3) or ""
            newline = match.group(4) or ""
            literal = _format_py_literal(overrides[key])
            new_lines.append(f"{key} = {literal}{comment}{newline}")
            matched.add(key)
        else:
            new_lines.append(line)

    missing = sorted(set(overrides.keys()) - matched)
    if missing:
        raise ValueError(f"Config keys not found in notebook config cell: {missing}")

    updated_src = "".join(new_lines)
    ast.parse(_strip_notebook_magics(updated_src))

    # Store line-split list so standard nbformat tooling stays happy.
    cells[target_idx]["source"] = updated_src.splitlines(keepends=True)
    return patched


def make_kernel_slug(exp_name: str) -> str:
    """Normalize an experiment name into a Kaggle-safe hyphenated kernel slug."""
    slug = re.sub(r"[^a-z0-9]+", "-", f"vlm-b3-{exp_name.lower()}").strip("-")
    return slug[:50].rstrip("-")


def build_kernel_metadata(
    username: str,
    exp_name: str,
    notebook_filename: str,
    kernel_sources: list[str],
    dataset_sources: list[str],
    is_private: bool = True,
) -> dict[str, Any]:
    """Construct kernel-metadata.json matching Kaggle CLI requirements."""
    slug = make_kernel_slug(exp_name)
    return {
        "id": f"{username}/{slug}",
        "title": slug,
        "code_file": notebook_filename,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": is_private,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": list(dataset_sources),
        "competition_sources": [],
        "kernel_sources": list(kernel_sources),
        "model_sources": [],
    }


def build_effective_overrides(spec: ExperimentSpec, args: argparse.Namespace) -> dict[str, Any]:
    """Apply optional CLI epoch overrides onto an ExperimentSpec."""
    overrides = dict(spec.overrides)
    if spec.suite == "seg2d" and args.seg_epochs is not None:
        overrides["NUM_EPOCHS"] = args.seg_epochs
    if spec.suite == "seg3d" and args.seg3d_epochs is not None:
        overrides["NUM_EPOCHS"] = args.seg3d_epochs
    return overrides


def stage_experiment(
    spec: ExperimentSpec,
    stage_root: Path,
    username: str,
    kernel_sources: list[str],
    dataset_sources: list[str],
    overrides: dict[str, Any],
    is_private: bool = True,
) -> tuple[Path, Path, dict[str, Any]]:
    """Create staging folder containing patched .ipynb and kernel-metadata.json."""
    src_nb = NOTEBOOKS_DIR / spec.notebook_file
    if not src_nb.is_file():
        raise FileNotFoundError(f"Base notebook missing: {src_nb}")

    stage_dir = stage_root / spec.name
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    nb_dict = json.loads(src_nb.read_text(encoding="utf-8"))
    patched_nb = patch_notebook_config(nb_dict, overrides)
    out_nb = stage_dir / spec.notebook_file
    out_nb.write_text(json.dumps(patched_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    metadata = build_kernel_metadata(
        username=username,
        exp_name=spec.name,
        notebook_filename=spec.notebook_file,
        kernel_sources=kernel_sources,
        dataset_sources=dataset_sources,
        is_private=is_private,
    )
    meta_path = stage_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return stage_dir, out_nb, metadata


def _run_cli(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    """Run subprocess capturing UTF-8 text output cleanly."""
    return subprocess.run(cmd, text=True, capture_output=True, check=False)


def parse_kernel_status(output: str) -> str:
    """Extract normalized status string from `kaggle kernels status` stdout."""
    lower = output.lower()
    if "complete" in lower:
        return "complete"
    if "error" in lower:
        return "error"
    if "cancel" in lower:
        return "cancelled"
    if "running" in lower or "queued" in lower:
        return "running"
    return "unknown"


def poll_kernel_until_done(
    kaggle_cmd: list[str],
    kernel_id: str,
    poll_seconds: int,
    timeout_minutes: int,
) -> tuple[str, str]:
    """Poll Kaggle kernel status until completion, failure, or timeout."""
    deadline = time.monotonic() + timeout_minutes * 60
    last_msg = ""
    while time.monotonic() < deadline:
        res = _run_cli([*kaggle_cmd, "kernels", "status", kernel_id])
        combined = f"{res.stdout}\n{res.stderr}".strip()
        status = parse_kernel_status(combined)
        now_str = datetime.now().strftime("%H:%M:%S")
        print(f"  [{now_str}] {kernel_id} -> {status} ({combined.splitlines()[-1] if combined else 'no output'})")
        last_msg = combined
        if status in {"complete", "error", "cancelled"}:
            return status, last_msg
        time.sleep(poll_seconds)
    return "timeout", last_msg


def collect_zip_from_download(dl_dir: Path, exp_name: str, dest_dir: Path) -> Path | None:
    """Copy only the target results_*.zip (never extract .nii.gz into repo) to dest_dir."""
    expected_name = f"results_{exp_name}.zip"
    candidates = sorted(dl_dir.rglob(expected_name))
    if not candidates:
        candidates = sorted(dl_dir.rglob("*.zip"))
    if not candidates:
        return None
    src_zip = candidates[0]
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_zip = dest_dir / expected_name
    shutil.copy2(src_zip, dest_zip)
    return dest_zip


def append_run_log(log_path: Path, entry: dict[str, Any]) -> None:
    """Append an experiment execution record to run_log.json safely."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if log_path.is_file():
        try:
            existing = json.loads(log_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = []
    existing.append(entry)
    log_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_benchmark_sync() -> None:
    """Trigger benchmark aggregation & Report.md synchronization."""
    if not AGGREGATOR_SCRIPT.is_file():
        return
    res = subprocess.run(
        [sys.executable, str(AGGREGATOR_SCRIPT), "--sync-report"],
        text=True,
        capture_output=True,
        check=False,
    )
    if res.returncode == 0:
        print("  -> Da cap nhat BENCHMARK_REPORT.md va Report.md.")
    else:
        print(f"  [WARN] Aggregator loi ({res.returncode}): {res.stderr.strip()}")


def select_experiments(suite: str, explicit_names: list[str] | None) -> list[ExperimentSpec]:
    """Resolve list of ExperimentSpecs from CLI filters."""
    if explicit_names:
        selected = []
        for name in explicit_names:
            if name not in EXPERIMENT_MAP:
                raise SystemExit(f"Unknown experiment '{name}'. Run --list to view valid names.")
            selected.append(EXPERIMENT_MAP[name])
        return selected
    if suite == "all":
        return list(EXPERIMENTS)
    return [spec for spec in EXPERIMENTS if spec.suite == suite]


def build_parser() -> argparse.ArgumentParser:
    """Define CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List all predefined Kaggle experiments and exit.")
    parser.add_argument("--check-auth", action="store_true", help="Verify Kaggle API authentication and exit.")
    parser.add_argument("--dry-run", action="store_true", help="Stage patched notebooks & metadata without pushing to Kaggle.")
    parser.add_argument("--suite", choices=("all", "cls", "seg2d", "seg3d"), default="all", help="Experiment suite to run.")
    parser.add_argument("--experiments", nargs="+", help="Run specific experiment names (overrides --suite).")
    parser.add_argument("--username", default=DEFAULT_USERNAME, help="Kaggle username owning the kernels.")
    parser.add_argument(
        "--data-kernel",
        default=DEFAULT_DATA_KERNEL,
        help="Kaggle kernel slug providing bhsd_processed_512.tar output (e.g. hoangvm26/vlm-ha-1-data-pre-processing).",
    )
    parser.add_argument("--data-dataset", action="append", default=[], help="Optional Kaggle dataset slug(s) instead of kernel output.")
    parser.add_argument("--seg-epochs", type=int, default=None, help="Override NUM_EPOCHS for seg2d runs (default 50).")
    parser.add_argument("--seg3d-epochs", type=int, default=None, help="Override NUM_EPOCHS for seg3d runs (default 50).")
    parser.add_argument("--poll-seconds", type=int, default=60, help="Polling interval in seconds.")
    parser.add_argument("--timeout-minutes", type=int, default=240, help="Timeout per Kaggle kernel in minutes.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip if results_<name>.zip already exists locally.")
    parser.add_argument("--fail-fast", action="store_true", help="Stop batch immediately if any kernel fails.")
    parser.add_argument("--no-sync", action="store_true", help="Do not run aggregate_benchmark_report.py after downloads.")
    parser.add_argument("--public", action="store_true", help="Push Kaggle kernels as public instead of private.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)

    if args.list:
        print(f"Configured experiments ({len(EXPERIMENTS)}):")
        for spec in EXPERIMENTS:
            print(f"  - {spec.name:30s} [{spec.suite:5s}] ({spec.notebook_file}) -> {spec.description}")
        return 0

    if args.check_auth:
        ok, msg = check_kaggle_auth()
        print(msg)
        return 0 if ok else 1

    specs = select_experiments(args.suite, args.experiments)
    if not specs:
        print("Khong co thu nghiem nao duoc chon.")
        return 1

    if not args.dry_run:
        ok, msg = check_kaggle_auth()
        if not ok:
            print(msg)
            return 1

    kaggle_cmd = resolve_kaggle_cmd()
    kernel_sources = [] if args.data_dataset else [args.data_kernel]
    dataset_sources = list(args.data_dataset)
    stage_root = Path(tempfile.gettempdir()) / "block3_kaggle_stage"
    dl_root = Path(tempfile.gettempdir()) / "block3_kaggle_dl"
    log_path = EXPERIMENTS_DIR / "run_log.json"

    for idx, spec in enumerate(specs, start=1):
        target_zip = EXPERIMENTS_DIR / f"results_{spec.name}.zip"
        if args.skip_existing and target_zip.is_file():
            print(f"[{idx}/{len(specs)}] SKIP {spec.name} (da co {target_zip.name})")
            continue

        overrides = build_effective_overrides(spec, args)
        stage_dir, _, metadata = stage_experiment(
            spec=spec,
            stage_root=stage_root,
            username=args.username,
            kernel_sources=kernel_sources,
            dataset_sources=dataset_sources,
            overrides=overrides,
            is_private=not args.public,
        )
        kernel_id = metadata["id"]
        print(f"[{idx}/{len(specs)}] {spec.name} -> {kernel_id} (stage: {stage_dir})")

        if args.dry_run:
            print(f"  [DRY-RUN] {' '.join([*kaggle_cmd, 'kernels', 'push', '-p', str(stage_dir)])}")
            print(f"  [DRY-RUN] {' '.join([*kaggle_cmd, 'kernels', 'output', kernel_id, '-p', str(dl_root / spec.name)])}")
            continue

        push_res = _run_cli([*kaggle_cmd, "kernels", "push", "-p", str(stage_dir)])
        if push_res.returncode != 0:
            err = f"{push_res.stdout}\n{push_res.stderr}".strip()
            print(f"  [ERROR] Push that bai: {err}")
            append_run_log(
                log_path,
                {"timestamp": datetime.now(timezone.utc).isoformat(), "experiment": spec.name, "kernel_id": kernel_id, "status": "push_failed", "detail": err},
            )
            if args.fail_fast:
                return 1
            continue

        status, detail = poll_kernel_until_done(
            kaggle_cmd=kaggle_cmd,
            kernel_id=kernel_id,
            poll_seconds=args.poll_seconds,
            timeout_minutes=args.timeout_minutes,
        )
        if status != "complete":
            print(f"  [ERROR] Kernel ket thuc voi trang thai '{status}': {detail}")
            append_run_log(
                log_path,
                {"timestamp": datetime.now(timezone.utc).isoformat(), "experiment": spec.name, "kernel_id": kernel_id, "status": status, "detail": detail},
            )
            if args.fail_fast:
                return 1
            continue

        exp_dl_dir = dl_root / spec.name
        if exp_dl_dir.exists():
            shutil.rmtree(exp_dl_dir)
        exp_dl_dir.mkdir(parents=True, exist_ok=True)
        out_res = _run_cli([*kaggle_cmd, "kernels", "output", kernel_id, "-p", str(exp_dl_dir)])
        copied_zip = collect_zip_from_download(exp_dl_dir, spec.name, EXPERIMENTS_DIR)
        shutil.rmtree(exp_dl_dir, ignore_errors=True)

        if out_res.returncode != 0 or copied_zip is None:
            print(f"  [ERROR] Khong tai duoc zip cho {spec.name}: {out_res.stderr.strip()}")
            append_run_log(
                log_path,
                {"timestamp": datetime.now(timezone.utc).isoformat(), "experiment": spec.name, "kernel_id": kernel_id, "status": "download_failed", "detail": out_res.stderr.strip()},
            )
            if args.fail_fast:
                return 1
            continue

        print(f"  [OK] Da tai {copied_zip}")
        append_run_log(
            log_path,
            {"timestamp": datetime.now(timezone.utc).isoformat(), "experiment": spec.name, "kernel_id": kernel_id, "status": "complete", "zip": copied_zip.name},
        )
        if not args.no_sync:
            run_benchmark_sync()

    if args.dry_run:
        print(f"Dry-run hoan tat ({len(specs)} thu nghiem da kiem tra AST va stage thanh cong).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
