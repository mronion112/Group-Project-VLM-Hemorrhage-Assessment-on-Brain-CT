"""Tests for Kaggle CLI experiment orchestration and automated benchmark aggregation."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

BLOCK3_DIR = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = BLOCK3_DIR / "tools" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import aggregate_benchmark_report as agg  # noqa: E402
import run_kaggle_experiments as krun  # noqa: E402


def _make_cls_zip(path: Path, exp_name: str, backbone: str, auc_val: float, use_legacy: bool = False) -> None:
    """Create a synthetic classification results zip in memory without imaging files."""
    labels = ("Any_ICH", "EDH", "SDH", "SAH", "IPH", "IVH")
    slice_lvl = {
        lbl: {"auroc": auc_val, "auprc": auc_val - 0.1, "sensitivity": 0.8, "specificity": 0.9, "f1": 0.75}
        for lbl in labels
    }
    case_lvl = {
        lbl: {"auroc": None if lbl == "Any_ICH" else auc_val - 0.05, "auprc": 0.8, "sensitivity": 1.0 if lbl == "Any_ICH" else 0.7, "specificity": 0.8, "f1": 0.72}
        for lbl in labels
    }
    test_payload = {
        "selected_mode": "blend",
        "selected_agg": "top2_mean",
        "num_test_cases": 30,
        "num_test_slices": 1015,
        "slice_level": slice_lvl,
        "case_level": case_lvl,
    }
    locked_payload = {
        "selected_mode": "blend",
        "selected_agg": "top2_mean",
        "slice_thresholds": {lbl: 0.5 for lbl in labels},
        "case_thresholds": {lbl: 0.5 for lbl in labels},
    }
    if not use_legacy:
        locked_payload["experiment_name"] = exp_name
        locked_payload["backbone"] = backbone
        locked_payload["use_stage2_seq"] = True

    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("test_metrics_summary.json", json.dumps(test_payload))
        zf.writestr("locked_thresholds.json", json.dumps(locked_payload))


def _make_seg_zip(path: Path, exp_name: str, arch: str, median_dice: float, spatial_dims: int = 2) -> None:
    """Create a synthetic segmentation results zip including a nested .nii.gz entry (never extracted)."""
    per_sub = {s: {"global_3d_dice": median_dice - 0.1} for s in ("EDH", "IPH", "IVH", "SAH", "SDH")}
    test_payload = {
        "experiment_name": exp_name,
        "arch": arch,
        "threshold": 0.4,
        "min_cc_voxels": 20,
        "summary": {
            "num_cases": 30,
            "whole_ich_mean_dice": median_dice - 0.05,
            "whole_ich_median_dice": median_dice,
            "whole_ich_q25_dice": median_dice - 0.12,
            "whole_ich_q75_dice": median_dice + 0.08,
            "mean_hd95_mm": 22.0,
            "median_hd95_mm": 11.5,
            "volume_mae_ml": 6.4,
            "volume_pearson_r": 0.975,
            "subtype_macro_global_dice": median_dice - 0.2,
            "subtype_macro_present_dice": median_dice - 0.25,
            "by_size": {
                "Small (<5 mL)": {"mean_dice": 0.4},
                "Medium (5-25 mL)": {"mean_dice": 0.65},
                "Large (>25 mL)": {"mean_dice": 0.78},
            },
            "per_subtype": per_sub,
        },
    }
    if spatial_dims == 3:
        test_payload["spatial_dims"] = 3
    else:
        test_payload["slice_mode"] = "2.5d"
        test_payload["in_channels"] = 9

    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("test_seg_summary.json", json.dumps(test_payload))
        zf.writestr("locked_seg_postproc.json", json.dumps({"experiment_name": exp_name, "arch": arch, "loss_type": "dice_ce"}))
        zf.writestr("sample_test_masks/dummy_mask.nii.gz", b"fake-nii-bytes")


def test_stage_all_kaggle_experiments_patches_config_and_validates_ast(tmp_path: Path):
    for spec in krun.EXPERIMENTS:
        stage_dir, out_nb, metadata = krun.stage_experiment(
            spec=spec,
            stage_root=tmp_path,
            username="hoangvm26",
            kernel_sources=["hoangvm26/vlm-ha-1-data-pre-processing"],
            dataset_sources=[],
            overrides=spec.overrides,
        )
        assert (stage_dir / "kernel-metadata.json").is_file()
        assert out_nb.is_file()
        assert metadata["id"].startswith("hoangvm26/vlm-b3-")
        assert metadata["enable_gpu"] is True
        assert metadata["enable_internet"] is True
        assert metadata["kernel_sources"] == ["hoangvm26/vlm-ha-1-data-pre-processing"]

        nb_src = "".join(
            "".join(c["source"])
            for c in json.loads(out_nb.read_text(encoding="utf-8"))["cells"]
            if c["cell_type"] == "code"
        )
        assert f'EXPERIMENT_NAME = "{spec.name}"' in nb_src


def test_collect_zip_from_download_copies_only_zip(tmp_path: Path):
    dl_dir = tmp_path / "dl"
    dest_dir = tmp_path / "dest"
    dl_dir.mkdir()
    (dl_dir / "extra_mask.nii.gz").write_bytes(b"should-not-be-copied")
    src_zip = dl_dir / "results_cls_densenet121_seq.zip"
    _make_cls_zip(src_zip, "cls_densenet121_seq", "densenet121", 0.91)

    copied = krun.collect_zip_from_download(dl_dir, "cls_densenet121_seq", dest_dir)
    assert copied == dest_dir / "results_cls_densenet121_seq.zip"
    assert copied.is_file()
    assert not list(dest_dir.glob("*.nii.gz"))


def test_aggregator_parses_zips_in_memory_and_syncs_report(tmp_path: Path):
    exp_dir = tmp_path / "experiments"
    out_dir = tmp_path / "results"
    exp_dir.mkdir()
    _make_cls_zip(exp_dir / "Block3_Part1_Classification_Results.zip", "cls_resnet34_seq_official", "resnet34", 0.884, use_legacy=True)
    _make_cls_zip(exp_dir / "results_cls_densenet121_seq.zip", "cls_densenet121_seq", "densenet121", 0.901, use_legacy=False)
    _make_seg_zip(exp_dir / "results_seg_segresnetds_25d_6cls.zip", "seg_segresnetds_25d_6cls", "segresnetds", 0.71, spatial_dims=2)
    _make_seg_zip(exp_dir / "results_seg3d_segresnet3d_6cls.zip", "seg3d_segresnet3d_6cls", "segresnet3d", 0.62, spatial_dims=3)

    report_md = tmp_path / "Report.md"
    report_md.write_text(
        "# Report\n\nKeep me.\n\n<!-- AUTO-BENCHMARK-START -->\nold\n<!-- AUTO-BENCHMARK-END -->\n\nTail.\n",
        encoding="utf-8",
    )

    cls_runs, seg_runs, synced = agg.run_aggregation(exp_dir, out_dir, report_md, sync_report=True)
    assert synced is True
    assert [r["experiment_name"] for r in cls_runs] == ["cls_densenet121_seq", "cls_resnet34_seq_official"]
    assert [r["experiment_name"] for r in seg_runs] == ["seg_segresnetds_25d_6cls", "seg3d_segresnet3d_6cls"]
    # Never extract imaging artifacts to disk
    assert not list(tmp_path.rglob("*.nii.gz"))

    bench_text = (out_dir / "BENCHMARK_REPORT.md").read_text(encoding="utf-8")
    assert "\u2014" not in bench_text
    assert "cls_densenet121_seq" in bench_text
    assert "seg3d_segresnet3d_6cls" in bench_text

    updated_report = report_md.read_text(encoding="utf-8")
    assert "Keep me." in updated_report
    assert "Tail." in updated_report
    assert "cls_densenet121_seq" in updated_report
    assert "\u2014" not in updated_report


def test_docs_and_papers_index_have_no_em_dash():
    for rel in ("docs/papers/README.md", "results/BENCHMARK_REPORT.md", "results/experiments/README.md", "Report.md", "docs/CITATIONS.md", "tools/README.md"):
        text = (BLOCK3_DIR / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Forbidden em-dash in {rel}"
