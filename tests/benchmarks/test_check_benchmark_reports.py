"""Tests for the benchmark run validator."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import check_benchmark_reports as reports

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
BASELINES = ROOT / "benchmarks" / "baselines" / "external_reference.json"
VALID = json.loads((FIXTURES / "run-valid.json").read_text(encoding="utf-8"))


def validate(run: dict, name: str | None = None, runs_root: Path | None = None) -> list[str]:
    """Return validator failures for one run document."""
    registry, failures = reports.load_baselines(BASELINES)
    assert failures == []
    path = Path(name or f"{run['run_id']}.json")
    return reports.check_run(run, path, registry, verify_git=False, runs_root=runs_root)


def test_repository_registry_is_valid() -> None:
    _, failures = reports.load_baselines(BASELINES)
    assert failures == []


def test_empty_runs_root_passes() -> None:
    _, failures = reports.collect_runs_failures(ROOT / "benchmarks" / "runs", BASELINES)
    assert failures == []


def test_valid_test_run_passes() -> None:
    assert validate(copy.deepcopy(VALID)) == []


def test_development_run_on_validation_split_passes() -> None:
    run = copy.deepcopy(VALID)
    run["dataset"]["split"] = "validation"
    run["dataset"]["label_scope"] = "slice"
    run["evaluation"] = {
        "unit": "slice",
        "aggregation": "max",
        "thresholds_selected_on": "none",
        "thresholds_locked": False,
        "development": True,
    }
    assert validate(run) == []


def test_collect_reads_run_files_only(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("notes", encoding="utf-8")
    (tmp_path / f"{VALID['run_id']}.json").write_text(json.dumps(VALID), encoding="utf-8")
    count, failures = reports.collect_runs_failures(tmp_path, BASELINES)
    assert count == 1
    assert failures == []


def test_run_id_must_match_file_name() -> None:
    failures = validate(copy.deepcopy(VALID), name="block3-20261130-other.json")
    assert any("does not match run_id" in failure for failure in failures)


def test_run_id_date_must_be_calendar_date() -> None:
    run = copy.deepcopy(VALID)
    run["run_id"] = "block3-20261301-champion-test"
    assert any("valid date" in failure for failure in validate(run))


def test_missing_runs_root_fails(tmp_path: Path) -> None:
    _, failures = reports.collect_runs_failures(tmp_path / "missing", BASELINES)
    assert any("missing runs root" in failure for failure in failures)


def test_run_id_prefix_must_match_block() -> None:
    run = copy.deepcopy(VALID)
    run["block"] = 2
    failures = validate(run)
    assert any("prefix does not match block" in failure for failure in failures)


def test_test_split_requires_locked_threshold() -> None:
    run = copy.deepcopy(VALID)
    run["evaluation"]["thresholds_locked"] = False
    assert any("thresholds_locked" in failure for failure in validate(run))


def test_test_split_requires_case_level_unit() -> None:
    run = copy.deepcopy(VALID)
    run["evaluation"]["unit"] = "slice"
    assert any("case level" in failure for failure in validate(run))


def test_test_split_requires_validation_selected_threshold() -> None:
    run = copy.deepcopy(VALID)
    run["evaluation"]["thresholds_selected_on"] = "test"
    assert any("selected on validation" in failure for failure in validate(run))


def test_development_run_cannot_use_test_split() -> None:
    run = copy.deepcopy(VALID)
    run["evaluation"]["development"] = True
    assert any("cannot use the test split" in failure for failure in validate(run))


def test_presence_counts_must_match_case_count() -> None:
    run = copy.deepcopy(VALID)
    run["tasks"]["presence"]["n_neg"] = 2
    assert any("case_count" in failure for failure in validate(run))


def test_subtype_counts_must_match_case_count() -> None:
    run = copy.deepcopy(VALID)
    run["tasks"]["subtype"]["per_class"]["SAH"]["n_pos"] = 1
    assert any("subtype.SAH" in failure for failure in validate(run))


def test_partial_status_requires_warnings() -> None:
    run = copy.deepcopy(VALID)
    run["status"] = "partial"
    assert any("warnings" in failure for failure in validate(run))


def test_failed_status_requires_errors() -> None:
    run = copy.deepcopy(VALID)
    run["status"] = "failed"
    assert any("errors" in failure for failure in validate(run))


def test_timestamp_must_be_utc_iso8601() -> None:
    run = copy.deepcopy(VALID)
    run["created_at_utc"] = "30-11-2026 08:30"
    assert any("ISO-8601" in failure for failure in validate(run))


def test_gpu_latency_requires_vram() -> None:
    run = copy.deepcopy(VALID)
    run["tasks"]["latency"]["device"] = "gpu"
    assert any("peak_vram_gb" in failure for failure in validate(run))


def test_cpu_latency_rejects_vram() -> None:
    run = copy.deepcopy(VALID)
    run["tasks"]["latency"]["peak_vram_gb"] = 4.1
    assert any("only meaningful for gpu" in failure for failure in validate(run))


def test_detection_requires_reason_when_not_applicable() -> None:
    run = copy.deepcopy(VALID)
    run["tasks"]["detection"] = {"applicable": False}
    assert any("tasks/detection" in failure for failure in validate(run))


def test_external_reference_must_exist() -> None:
    run = copy.deepcopy(VALID)
    run["external_comparison"][0]["baseline_id"] = "unknown-baseline"
    assert any("unknown baseline" in failure for failure in validate(run))


def test_external_metric_must_be_recorded() -> None:
    run = copy.deepcopy(VALID)
    run["external_comparison"][0]["baseline_id"] = "qure-ai-lancet-2018"
    run["external_comparison"][0]["metric"] = "dice"
    assert any("not recorded" in failure for failure in validate(run))


def test_duplicate_external_reference_rejected() -> None:
    run = copy.deepcopy(VALID)
    run["external_comparison"].append(copy.deepcopy(run["external_comparison"][0]))
    assert any("repeats" in failure for failure in validate(run))


def test_supersedes_requires_existing_run(tmp_path: Path) -> None:
    run = copy.deepcopy(VALID)
    run["supersedes"] = "block3-20261101-older-run"
    assert any("missing run" in failure for failure in validate(run, runs_root=tmp_path))


def test_supersedes_rejects_self_reference() -> None:
    run = copy.deepcopy(VALID)
    run["supersedes"] = run["run_id"]
    assert any("itself" in failure for failure in validate(run, runs_root=ROOT))


def test_supersedes_requires_newer_run(tmp_path: Path) -> None:
    run = copy.deepcopy(VALID)
    run["supersedes"] = "block3-20261101-older-run"
    older = copy.deepcopy(VALID)
    older["run_id"] = "block3-20261101-older-run"
    older["created_at_utc"] = "2026-12-01T00:00:00Z"
    (tmp_path / f"{older['run_id']}.json").write_text(json.dumps(older), encoding="utf-8")
    assert any("must be newer" in failure for failure in validate(run, runs_root=tmp_path))


def test_duplicate_baseline_metric_rejected(tmp_path: Path) -> None:
    document = json.loads(BASELINES.read_text(encoding="utf-8"))
    entry = copy.deepcopy(document["entries"][2])
    entry["values"].append(copy.deepcopy(entry["values"][0]))
    document["entries"].append(entry)
    entry["id"] = "instance-2022-duplicate"
    path = tmp_path / "external_reference.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    _, failures = reports.load_baselines(path)
    assert any("duplicate metric" in failure for failure in failures)


def test_baseline_value_out_of_range_rejected(tmp_path: Path) -> None:
    document = json.loads(BASELINES.read_text(encoding="utf-8"))
    document["entries"][0]["values"][0]["value"] = 1.5
    path = tmp_path / "external_reference.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    _, failures = reports.load_baselines(path)
    assert any("outside [0, 1]" in failure for failure in failures)


def test_missing_registry_fails(tmp_path: Path) -> None:
    _, failures = reports.load_baselines(tmp_path / "missing.json")
    assert any("missing baseline registry" in failure for failure in failures)


def test_malformed_registry_values_do_not_crash(tmp_path: Path) -> None:
    document = json.loads(BASELINES.read_text(encoding="utf-8"))
    document["entries"][0]["values"] = [1, {"metric": "auc"}]
    path = tmp_path / "external_reference.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    _, failures = reports.load_baselines(path)
    assert failures


def test_unknown_git_commit_is_reported() -> None:
    error = reports.git_commit_error("deadbeef" * 5)
    assert error is not None
    assert "git_commit" in error


def test_cli_single_run_passes(tmp_path: Path) -> None:
    path = tmp_path / f"{VALID['run_id']}.json"
    path.write_text(json.dumps(VALID), encoding="utf-8")
    assert reports.main(["--run", str(path)]) == 0


def test_cli_verify_git_rejects_unknown_commit(tmp_path: Path) -> None:
    path = tmp_path / f"{VALID['run_id']}.json"
    path.write_text(json.dumps(VALID), encoding="utf-8")
    assert reports.main(["--run", str(path), "--verify-git"]) == 1
