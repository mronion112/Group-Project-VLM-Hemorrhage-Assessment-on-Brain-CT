#!/usr/bin/env python3
"""Validate benchmark run reports and the external baseline registry."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import jsonschema

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_DIR = ROOT / "benchmarks" / "schema"
RUN_SCHEMA = "benchmark_report.schema.json"
BASELINE_SCHEMA = "external_reference.schema.json"
RUN_ID_RE = re.compile(r"^block(?P<block>[1-6])-(?P<date>\d{8})-(?P<slug>[a-z0-9]+(?:-[a-z0-9]+)*)$")
TIMESTAMP_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d{1,9})?)?(Z|[+-]\d{2}:\d{2})$"
)
SUBTYPE_KEYS = ("EDH", "SDH", "SAH", "IPH", "IVH")
STATUS_VALUES = frozenset({"ok", "partial", "failed"})
UNIT_METRICS = {"auc", "auprc", "sensitivity", "specificity", "dice", "f1", "precision", "macro_f1"}
NON_NEGATIVE_METRICS = {"hd95_mm", "froc"}
VALIDATOR_CLASS = jsonschema.Draft202012Validator


def load_json(path: Path) -> Any:
    """Load a JSON document, raising ValueError with the file name on failure."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path.name}: invalid JSON: {error}") from error


def schema_errors(document: Any, schema_name: str) -> list[str]:
    """Return schema violations for one document."""
    schema = load_json(SCHEMA_DIR / schema_name)
    validator = VALIDATOR_CLASS(schema)
    failures: list[str] = []
    for error in sorted(validator.iter_errors(document), key=lambda item: list(item.path)):
        location = "/".join(str(part) for part in error.path) or "<root>"
        failures.append(f"{location}: {error.message}")
    return failures


def is_utc_timestamp(value: object) -> bool:
    """Report whether value is an ISO-8601 timestamp with a UTC offset."""
    if not isinstance(value, str) or not TIMESTAMP_RE.match(value):
        return False
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


def load_baselines(path: Path) -> tuple[dict[str, dict], list[str]]:
    """Load and validate the external baseline registry, keyed by entry id."""
    failures: list[str] = []
    if not path.is_file():
        return {}, [f"missing baseline registry: {path}"]
    try:
        document = load_json(path)
    except ValueError as error:
        return {}, [str(error)]
    failures.extend(f"baselines: {failure}" for failure in schema_errors(document, BASELINE_SCHEMA))

    entries = document.get("entries", []) if isinstance(document, dict) else []
    registry: dict[str, dict] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        entry_id = entry.get("id")
        if not isinstance(entry_id, str):
            continue
        if entry_id in registry:
            failures.append(f"baselines: duplicate entry id: {entry_id}")
        registry[entry_id] = entry
        metrics = entry.get("values", [])
        seen: set[str] = set()
        for value in metrics:
            if not isinstance(value, dict):
                continue
            metric = value.get("metric")
            if metric in seen:
                failures.append(f"baselines: {entry_id}: duplicate metric: {metric}")
            seen.add(metric)
            number = value.get("value")
            if not isinstance(number, (int, float)):
                continue
            if metric in UNIT_METRICS and not 0 <= number <= 1:
                failures.append(f"baselines: {entry_id}: {metric} outside [0, 1]")
            if metric in NON_NEGATIVE_METRICS and number < 0:
                failures.append(f"baselines: {entry_id}: {metric} is negative")
    return registry, failures


def check_presence_counts(run: dict) -> list[str]:
    """Check presence counts against the reported cohort."""
    failures: list[str] = []
    presence = run["tasks"]["presence"]
    case_count = run["dataset"]["case_count"]
    if presence["n_pos"] + presence["n_neg"] != case_count:
        failures.append("presence counts do not add up to dataset.case_count")
    prevalence = run["dataset"]["prevalence"].get("ICH")
    if presence["n_pos"] == 0 and prevalence:
        failures.append("prevalence.ICH is non-zero while presence.n_pos is zero")
    if presence["n_pos"] == case_count and prevalence is not None and prevalence == 0:
        failures.append("prevalence.ICH is zero while every case is positive")
    ci95 = presence.get("ci95")
    if ci95 and ci95["lower"] > ci95["upper"]:
        failures.append("presence.ci95 lower bound exceeds upper bound")
    if ci95 and not ci95["lower"] <= presence[ci95["metric"]] <= ci95["upper"]:
        failures.append(f"presence.ci95 does not contain presence.{ci95['metric']}")
    return failures


def check_subtype_counts(run: dict) -> list[str]:
    """Check per-subtype counts and missing classes."""
    failures: list[str] = []
    case_count = run["dataset"]["case_count"]
    per_class = run["tasks"]["subtype"]["per_class"]
    missing = [key for key in SUBTYPE_KEYS if key not in per_class]
    if missing:
        failures.append(f"subtype.per_class is missing: {', '.join(missing)}")
    for key, metrics in per_class.items():
        if metrics["n_pos"] + metrics["n_neg"] != case_count:
            failures.append(f"subtype.{key} counts do not add up to dataset.case_count")
    return failures


def check_label_consistency(run: dict) -> list[str]:
    """Check label scope and classification unit against the cohort."""
    failures: list[str] = []
    dataset = run["dataset"]
    evaluation = run["evaluation"]
    if dataset["split"] == "test" and not evaluation["development"]:
        if evaluation["unit"] != "case":
            failures.append("test runs must evaluate presence and subtype at case level")
        if not evaluation["thresholds_locked"]:
            failures.append("test runs require evaluation.thresholds_locked")
        if evaluation["thresholds_selected_on"] != "validation":
            failures.append("test runs require thresholds selected on validation")
    if evaluation["development"] and dataset["split"] == "test":
        failures.append("development runs cannot use the test split")
    return failures


def check_external_refs(run: dict, registry: dict[str, dict]) -> list[str]:
    """Check external comparison references against the baseline registry."""
    failures: list[str] = []
    seen: set[tuple[str, str]] = set()
    for reference in run["external_comparison"]:
        baseline_id = reference["baseline_id"]
        metric = reference["metric"]
        key = (baseline_id, metric)
        if key in seen:
            failures.append(f"external_comparison repeats {baseline_id}/{metric}")
        seen.add(key)
        entry = registry.get(baseline_id)
        if entry is None:
            failures.append(f"external_comparison references unknown baseline: {baseline_id}")
            continue
        known = {
            value["metric"]
            for value in entry.get("values", [])
            if isinstance(value, dict) and isinstance(value.get("metric"), str)
        }
        if metric not in known:
            failures.append(f"external_comparison metric {metric} is not recorded for {baseline_id}")
    return failures


def check_timestamps(run: dict) -> list[str]:
    """Check the run and provenance timestamps."""
    failures: list[str] = []
    for field in ("created_at_utc",):
        if not is_utc_timestamp(run[field]):
            failures.append(f"{field} is not an ISO-8601 UTC timestamp")
    evaluated_at = run["provenance"].get("evaluated_at_utc")
    if evaluated_at is not None and not is_utc_timestamp(evaluated_at):
        failures.append("provenance.evaluated_at_utc is not an ISO-8601 UTC timestamp")
    return failures


def check_status(run: dict) -> list[str]:
    """Check status severity against the reported warnings and errors."""
    failures: list[str] = []
    status = run["status"]
    if status not in STATUS_VALUES:
        return [f"unknown status: {status}"]
    if status == "partial" and not run["warnings"]:
        failures.append("status partial requires non-empty warnings")
    if status == "failed" and not run["errors"]:
        failures.append("status failed requires non-empty errors")
    return failures


def check_latency(run: dict) -> list[str]:
    """Check latency fields against the declared device."""
    failures: list[str] = []
    latency = run["tasks"]["latency"]
    if latency["device"] == "cpu" and "peak_vram_gb" in latency:
        failures.append("latency.peak_vram_gb is only meaningful for gpu devices")
    return failures


def check_identity(run: dict, path: Path) -> list[str]:
    """Check that the run id matches the file name, block number and date."""
    failures: list[str] = []
    run_id = run["run_id"]
    match = RUN_ID_RE.match(run_id)
    if match is None:
        return [f"run_id does not follow block<N>-<YYYYMMDD>-<slug>: {run_id}"]
    try:
        datetime.strptime(match.group("date"), "%Y%m%d")
    except ValueError:
        failures.append(f"run_id does not contain a valid date: {match.group('date')}")
    if str(run["block"]) != match.group("block"):
        failures.append("run_id prefix does not match block")
    if path.stem != run_id:
        failures.append(f"file name {path.stem} does not match run_id")
    return failures


def check_supersedes(run: dict, runs_root: Path) -> list[str]:
    """Check that a superseded run exists and is older."""
    failures: list[str] = []
    supersedes = run.get("supersedes")
    if not supersedes:
        return failures
    if supersedes == run["run_id"]:
        return ["supersedes references the run itself"]
    previous = runs_root / f"{supersedes}.json"
    if not previous.is_file():
        return [f"supersedes references a missing run: {supersedes}"]
    try:
        previous_run = load_json(previous)
    except ValueError as error:
        return [str(error)]
    if not isinstance(previous_run, dict):
        return [f"superseded run is not a JSON object: {supersedes}"]
    previous_created_raw = previous_run.get("created_at_utc")
    if not isinstance(previous_created_raw, str) or not is_utc_timestamp(previous_created_raw):
        return [f"superseded run has an invalid created_at_utc: {supersedes}"]
    previous_created = datetime.fromisoformat(previous_created_raw.replace("Z", "+00:00"))
    if previous_created >= datetime.fromisoformat(run["created_at_utc"].replace("Z", "+00:00")):
        failures.append("superseding run must be newer than the run it replaces")
    return failures


def git_commit_error(commit: str) -> str | None:
    """Return a reason when commit is missing or unreachable from HEAD."""
    git_binary = shutil.which("git")
    if git_binary is None or not (ROOT / ".git").exists():
        return None
    # The commit string is limited to hexadecimal characters by the schema.
    exists = subprocess.run(  # noqa: S603
        [git_binary, "cat-file", "-e", f"{commit}^{{commit}}"],
        cwd=ROOT,
        check=False,
        capture_output=True,
    )
    if exists.returncode != 0:
        return f"provenance.git_commit is unknown: {commit}"
    ancestor = subprocess.run(  # noqa: S603
        [git_binary, "merge-base", "--is-ancestor", commit, "HEAD"],
        cwd=ROOT,
        check=False,
        capture_output=True,
    )
    if ancestor.returncode != 0:
        return f"provenance.git_commit is not reachable from HEAD: {commit}"
    return None


def check_run(
    run: object,
    path: Path,
    registry: dict[str, dict],
    *,
    verify_git: bool,
    runs_root: Path | None = None,
) -> list[str]:
    """Return every failure for one run report."""
    failures = [f"{path.name}: {failure}" for failure in schema_errors(run, RUN_SCHEMA)]
    if failures or not isinstance(run, dict):
        return failures

    checks = [
        check_identity(run, path),
        check_status(run),
        check_timestamps(run),
        check_presence_counts(run),
        check_subtype_counts(run),
        check_label_consistency(run),
        check_latency(run),
        check_external_refs(run, registry),
    ]
    if runs_root is not None:
        checks.append(check_supersedes(run, runs_root))
    if verify_git:
        error = git_commit_error(run["provenance"]["git_commit"])
        if error:
            checks.append([error])
    for check in checks:
        failures.extend(f"{path.name}: {failure}" for failure in check)
    return failures


def collect_runs_failures(
    runs_root: Path,
    baselines_path: Path,
    *,
    verify_git: bool = False,
) -> tuple[int, list[str]]:
    """Validate every run report below runs_root."""
    registry, failures = load_baselines(baselines_path)
    count = 0
    if not runs_root.is_dir():
        failures.append(f"missing runs root: {runs_root}")
        return count, failures
    for path in sorted(runs_root.glob("*.json")):
        count += 1
        try:
            run = load_json(path)
        except ValueError as error:
            failures.append(str(error))
            continue
        if not isinstance(run, dict):
            failures.append(f"{path.name}: run report must be a JSON object")
            continue
        failures.extend(check_run(run, path, registry, verify_git=verify_git, runs_root=runs_root))
    return count, failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate benchmark run reports and external baselines.")
    parser.add_argument("--runs-root", type=Path, default=ROOT / "benchmarks" / "runs")
    parser.add_argument("--run", type=Path, default=None, help="Validate a single run file.")
    parser.add_argument(
        "--baselines",
        type=Path,
        default=ROOT / "benchmarks" / "baselines" / "external_reference.json",
    )
    parser.add_argument("--verify-git", action="store_true", help="Require provenance commits to be reachable from HEAD.")
    args = parser.parse_args(argv)

    if args.verify_git and not (ROOT / ".git").exists():
        print("INVALID: --verify-git requires a git checkout")
        return 1

    if args.run is not None:
        registry, failures = load_baselines(args.baselines)
        try:
            run = load_json(args.run)
        except ValueError as error:
            failures.append(str(error))
        else:
            if isinstance(run, dict):
                failures.extend(
                    check_run(run, args.run, registry, verify_git=args.verify_git, runs_root=args.run.parent)
                )
            else:
                failures.append(f"{args.run.name}: run report must be a JSON object")
        count = 1
    else:
        count, failures = collect_runs_failures(args.runs_root, args.baselines, verify_git=args.verify_git)

    for failure in failures:
        print(f"INVALID: {failure}")
    print(f"{'OK' if not failures else 'FAILED'}: benchmark runs ({count})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
