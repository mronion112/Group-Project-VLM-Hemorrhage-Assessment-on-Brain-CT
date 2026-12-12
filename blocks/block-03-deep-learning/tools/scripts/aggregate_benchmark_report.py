#!/usr/bin/env python3
"""Aggregate Block 3 result zips into BENCHMARK_REPORT.md, CSV/JSON summaries, and Report.md."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BLOCK3_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_EXPERIMENTS_DIR = BLOCK3_ROOT / "results" / "experiments"
DEFAULT_OUTPUT_DIR = BLOCK3_ROOT / "results"
DEFAULT_REPORT_MD = BLOCK3_ROOT / "Report.md"

SYNC_START_MARKER = "<!-- AUTO-BENCHMARK-START -->"
SYNC_END_MARKER = "<!-- AUTO-BENCHMARK-END -->"

CLS_LABELS = ("Any_ICH", "EDH", "SDH", "SAH", "IPH", "IVH")
CLS_4SUB = ("SDH", "SAH", "IPH", "IVH")
CLS_5SUB = ("EDH", "SDH", "SAH", "IPH", "IVH")
SEG_SUBTYPES = ("IPH", "SDH", "IVH", "SAH", "EDH")


def _safe_mean(values: list[float | None]) -> float | None:
    """Compute arithmetic mean ignoring None values."""
    clean = [float(v) for v in values if v is not None]
    return (sum(clean) / len(clean)) if clean else None


def _fmt_float(value: float | None, digits: int = 4, suffix: str = "") -> str:
    """Format optional floating-point metric safely."""
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}{suffix}"


def _fmt_pct(value: float | None, digits: int = 1) -> str:
    """Format probability in [0, 1] as percentage string."""
    if value is None:
        return "N/A"
    return f"{value * 100.0:.{digits}f}%"


def _read_zip_json(zf: zipfile.ZipFile, filename: str) -> dict[str, Any] | None:
    """Read a JSON file inside a ZipFile by exact basename without extracting to disk."""
    matches = [name for name in zf.namelist() if Path(name).name == filename]
    if not matches:
        return None
    raw = zf.read(matches[0]).decode("utf-8")
    return json.loads(raw)


def parse_classification_zip(zip_path: Path) -> dict[str, Any] | None:
    """Parse classification metrics directly from a result .zip archive."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        test_data = _read_zip_json(zf, "test_metrics_summary.json")
        if test_data is None:
            return None
        locked = _read_zip_json(zf, "locked_thresholds.json") or {}

    is_official = zip_path.name == "Block3_Part1_Classification_Results.zip"
    exp_name = locked.get("experiment_name") or (
        "cls_resnet34_seq_official" if is_official else zip_path.stem.removeprefix("results_")
    )
    backbone = locked.get("backbone") or ("resnet34" if is_official else "unknown")
    use_stage2 = locked.get("use_stage2_seq")
    if use_stage2 is None:
        use_stage2 = test_data.get("selected_mode", "stage1") != "stage1"
    source = "Modal / Official" if is_official else "Kaggle / Modular"

    slice_lvl = test_data.get("slice_level", {})
    case_lvl = test_data.get("case_level", {})

    slice_mean_auroc_6 = _safe_mean([slice_lvl.get(lbl, {}).get("auroc") for lbl in CLS_LABELS])
    case_4sub_mean_auroc = _safe_mean([case_lvl.get(lbl, {}).get("auroc") for lbl in CLS_4SUB])
    case_4sub_macro_f1 = _safe_mean([case_lvl.get(lbl, {}).get("f1") for lbl in CLS_4SUB])
    case_5sub_mean_auroc = test_data.get("case_level_5subtype_mean_auroc")
    if case_5sub_mean_auroc is None:
        case_5sub_mean_auroc = _safe_mean([case_lvl.get(lbl, {}).get("auroc") for lbl in CLS_5SUB])
    case_5sub_macro_f1 = test_data.get("case_level_5subtype_macro_f1")
    if case_5sub_macro_f1 is None:
        case_5sub_macro_f1 = _safe_mean([case_lvl.get(lbl, {}).get("f1") for lbl in CLS_5SUB])

    any_slice = slice_lvl.get("Any_ICH", {})
    any_case = case_lvl.get("Any_ICH", {})

    record: dict[str, Any] = {
        "zip_name": zip_path.name,
        "experiment_name": exp_name,
        "source": source,
        "backbone": backbone,
        "use_stage2_seq": bool(use_stage2),
        "selected_mode": test_data.get("selected_mode", "N/A"),
        "selected_agg": test_data.get("selected_agg", "N/A"),
        "num_test_cases": test_data.get("num_test_cases"),
        "num_test_slices": test_data.get("num_test_slices"),
        "slice_mean_auroc_6": slice_mean_auroc_6,
        "slice_any_ich_auroc": any_slice.get("auroc"),
        "slice_any_ich_sens": any_slice.get("sensitivity"),
        "slice_any_ich_spec": any_slice.get("specificity"),
        "slice_any_ich_f1": any_slice.get("f1"),
        "case_any_ich_sens": any_case.get("sensitivity"),
        "case_4sub_mean_auroc": case_4sub_mean_auroc,
        "case_4sub_macro_f1": case_4sub_macro_f1,
        "case_5sub_mean_auroc": case_5sub_mean_auroc,
        "case_5sub_macro_f1": case_5sub_macro_f1,
        "slice_sub_auroc": {lbl: slice_lvl.get(lbl, {}).get("auroc") for lbl in CLS_5SUB},
        "case_sub_auroc": {lbl: case_lvl.get(lbl, {}).get("auroc") for lbl in CLS_5SUB},
    }
    return record


def parse_segmentation_zip(zip_path: Path) -> dict[str, Any] | None:
    """Parse 2D/2.5D/3D segmentation metrics directly from a result .zip archive."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        test_data = _read_zip_json(zf, "test_seg_summary.json")
        if test_data is None:
            return None
        locked = _read_zip_json(zf, "locked_seg_postproc.json") or {}

    is_official = zip_path.name == "Block3_Part2_Segmentation_Results.zip"
    exp_name = (
        test_data.get("experiment_name")
        or locked.get("experiment_name")
        or ("seg_segresnetds_25d_80ep_official" if is_official else zip_path.stem.removeprefix("results_"))
    )
    arch = test_data.get("arch") or locked.get("arch") or ("segresnetds" if is_official else "unknown")

    spatial_dims = test_data.get("spatial_dims") or locked.get("spatial_dims")
    slice_mode = test_data.get("slice_mode") or locked.get("slice_mode")
    if spatial_dims == 3:
        dim_mode = "3D patch"
    elif slice_mode:
        in_ch = test_data.get("in_channels") or locked.get("in_channels")
        dim_mode = f"{slice_mode} ({in_ch}ch)" if in_ch else str(slice_mode)
    elif is_official:
        dim_mode = "2.5d (9ch)"
    else:
        dim_mode = "unknown"

    loss_type = locked.get("loss_type") or ("dice_ce" if is_official else "N/A")
    source = "Modal A100 / Official" if is_official else "Kaggle / Modular"

    summary = test_data.get("summary", {})
    by_size = summary.get("by_size", {})
    per_sub = summary.get("per_subtype", {})

    return {
        "zip_name": zip_path.name,
        "experiment_name": exp_name,
        "source": source,
        "arch": arch,
        "dim_mode": dim_mode,
        "loss_type": loss_type,
        "threshold": test_data.get("threshold"),
        "min_cc_voxels": test_data.get("min_cc_voxels"),
        "num_cases": summary.get("num_cases"),
        "whole_ich_mean_dice": summary.get("whole_ich_mean_dice"),
        "whole_ich_median_dice": summary.get("whole_ich_median_dice"),
        "whole_ich_q25_dice": summary.get("whole_ich_q25_dice"),
        "whole_ich_q75_dice": summary.get("whole_ich_q75_dice"),
        "small_dice": by_size.get("Small (<5 mL)", {}).get("mean_dice"),
        "medium_dice": by_size.get("Medium (5-25 mL)", {}).get("mean_dice"),
        "large_dice": by_size.get("Large (>25 mL)", {}).get("mean_dice"),
        "mean_hd95_mm": summary.get("mean_hd95_mm"),
        "median_hd95_mm": summary.get("median_hd95_mm"),
        "volume_mae_ml": summary.get("volume_mae_ml"),
        "volume_pearson_r": summary.get("volume_pearson_r"),
        "subtype_macro_global_dice": summary.get("subtype_macro_global_dice"),
        "subtype_macro_present_dice": summary.get("subtype_macro_present_dice"),
        "sub_global_dice": {sub: per_sub.get(sub, {}).get("global_3d_dice") for sub in SEG_SUBTYPES},
    }


def collect_experiments(experiments_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Scan all .zip files inside experiments_dir and return sorted classification & segmentation runs."""
    cls_runs: list[dict[str, Any]] = []
    seg_runs: list[dict[str, Any]] = []
    if not experiments_dir.is_dir():
        return cls_runs, seg_runs

    for zp in sorted(experiments_dir.glob("*.zip")):
        try:
            cls_rec = parse_classification_zip(zp)
            if cls_rec is not None:
                cls_runs.append(cls_rec)
            seg_rec = parse_segmentation_zip(zp)
            if seg_rec is not None:
                seg_runs.append(seg_rec)
        except zipfile.BadZipFile:
            print(f"[WARN] Bo qua file zip loi: {zp}", file=sys.stderr)

    cls_runs.sort(key=lambda r: (r["slice_mean_auroc_6"] or -1.0), reverse=True)
    seg_runs.sort(key=lambda r: (r["whole_ich_median_dice"] or -1.0), reverse=True)
    return cls_runs, seg_runs


def _build_cls_tables(cls_runs: list[dict[str, Any]]) -> list[str]:
    """Build markdown lines for Classification comparison tables."""
    if not cls_runs:
        return ["_Chưa có file `.zip` kết quả Phân loại nào trong `results/experiments/`._"]

    lines = [
        "| Thử nghiệm (`EXPERIMENT_NAME`) | Nguồn | Backbone & Stage 2 | Mode / Agg | Slice Mean AUROC (6) | Slice `Any_ICH` AUROC | Case `Any_ICH` Sens | Case 4-Sub AUROC | Case 4-Sub Macro-F1 | Case 5-Sub AUROC | Archive |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in cls_runs:
        s2_lbl = "+ Bi-GRU Seq" if r["use_stage2_seq"] else "Stage 1 only"
        lines.append(
            f"| `{r['experiment_name']}` | {r['source']} | `{r['backbone']}` ({s2_lbl}) | `{r['selected_mode']}` / `{r['selected_agg']}` | "
            f"**{_fmt_float(r['slice_mean_auroc_6'])}** | {_fmt_float(r['slice_any_ich_auroc'])} | {_fmt_pct(r['case_any_ich_sens'])} | "
            f"**{_fmt_float(r['case_4sub_mean_auroc'])}** | {_fmt_float(r['case_4sub_macro_f1'])} | {_fmt_float(r['case_5sub_mean_auroc'])} | `{r['zip_name']}` |"
        )

    lines.extend([
        "",
        "#### Chi tiết AUROC từng thể xuất huyết (Slice / Case) trên 30 ca Test",
        "",
        "| Thử nghiệm | `IPH` (Slice / Case) | `IVH` (Slice / Case) | `SAH` (Slice / Case) | `SDH` (Slice / Case) | `EDH` (Slice / Case) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in cls_runs:
        ss = r["slice_sub_auroc"]
        cs = r["case_sub_auroc"]
        lines.append(
            f"| `{r['experiment_name']}` | "
            + " | ".join(f"{_fmt_float(ss[k])} / {_fmt_float(cs[k])}" for k in ("IPH", "IVH", "SAH", "SDH", "EDH"))
            + " |"
        )
    return lines


def _build_seg_tables(seg_runs: list[dict[str, Any]]) -> list[str]:
    """Build markdown lines for Segmentation comparison tables."""
    if not seg_runs:
        return ["_Chưa có file `.zip` kết quả Phân đoạn nào trong `results/experiments/`._"]

    lines = [
        "| Thử nghiệm (`EXPERIMENT_NAME`) | Nguồn | Kiến trúc / Chiều | Loss | Hậu xử lý (`th / min_cc`) | Whole Median Dice (IQR) | Whole Mean Dice | Large >25mL / Small <5mL | Median HD95 (mm) | Volume MAE (mL) | Pearson `r` | 5-Sub Macro Global | Archive |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in seg_runs:
        iqr = f" ({_fmt_float(r['whole_ich_q25_dice'], 3)}-{_fmt_float(r['whole_ich_q75_dice'], 3)})"
        lines.append(
            f"| `{r['experiment_name']}` | {r['source']} | `{r['arch']}` / {r['dim_mode']} | `{r['loss_type']}` | "
            f"`{_fmt_float(r['threshold'], 2)}` / `{r['min_cc_voxels']}` | **{_fmt_float(r['whole_ich_median_dice'])}**{iqr} | "
            f"**{_fmt_float(r['whole_ich_mean_dice'])}** | {_fmt_float(r['large_dice'])} / {_fmt_float(r['small_dice'])} | "
            f"{_fmt_float(r['median_hd95_mm'], 2)} | **{_fmt_float(r['volume_mae_ml'], 2)}** | **{_fmt_float(r['volume_pearson_r'])}** | "
            f"**{_fmt_float(r['subtype_macro_global_dice'])}** | `{r['zip_name']}` |"
        )

    lines.extend([
        "",
        "#### Chi tiết Global 3D Dice từng màu (`0..5`) trên 30 ca Test",
        "",
        "| Thử nghiệm | `2: IPH` | `5: SDH` | `3: IVH` | `4: SAH` | `1: EDH` | 5-Sub Macro Global |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in seg_runs:
        sg = r["sub_global_dice"]
        lines.append(
            f"| `{r['experiment_name']}` | "
            + " | ".join(f"{_fmt_float(sg[sub])}" for sub in SEG_SUBTYPES)
            + f" | **{_fmt_float(r['subtype_macro_global_dice'])}** |"
        )
    return lines


def generate_benchmark_markdown(cls_runs: list[dict[str, Any]], seg_runs: list[dict[str, Any]]) -> str:
    """Render full BENCHMARK_REPORT.md with verified run tables and paper citations."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Báo cáo Tổng hợp Hiệu năng Đa thuật toán Block 3 (`BENCHMARK_REPORT.md`)",
        "",
        f"> **Cập nhật tự động lúc:** `{now_str}` từ `{len(cls_runs)}` gói Phân loại và `{len(seg_runs)}` gói Phân đoạn trong `results/experiments/`.  ",
        "> **Backlink dự án:** [Report.md (Báo cáo chính thức Block 3)](../Report.md) | [docs/CITATIONS.md](../docs/CITATIONS.md) | [Thư viện PDF Bài báo Gốc](../docs/papers/README.md) | [INTEGRATION_STATUS.md](../../../docs/INTEGRATION_STATUS.md)",
        "",
        "---",
        "",
        "## Phần A: So sánh Hiệu năng Phân loại (`Classification`, 30 ca Test / 1,015 lát cắt)",
        "",
        *_build_cls_tables(cls_runs),
        "",
        "---",
        "",
        "## Phần B: So sánh Hiệu năng Phân đoạn 3D Đa lớp `0..5` (`Segmentation`, 30 ca Test)",
        "",
        *_build_seg_tables(seg_runs),
        "",
        "---",
        "",
        "## Phần C: Đối chiếu Dẫn chứng Khoa học từ Hai Đội Vô địch & Benchmark Quốc tế",
        "",
        "Các con số dưới đây được trích xuất trực tiếp từ toàn văn các bài báo khoa học đã tải sẵn trong [docs/papers/](../docs/papers/README.md):",
        "",
        "| Công trình / Đội vô địch | Bài toán & Dữ liệu gốc | Chỉ số xác thực từ bài báo gốc | Tài liệu PDF cục bộ |",
        "| :--- | :--- | :--- | :--- |",
        "| **RSNA 2019 #1 (`SeuTao` / Wang, Shen et al., 2021)** | Phân loại `ICH` + 5 thể (RSNA 19,530 train scans / `Batch-1` 2,214 test scans) | Private `Batch-2` `log-loss = 0.04383`; `Batch-1`: `2D-CNN AUC 0.961` -> `+ 2 Seq Models (GRU) 0.975` -> `Ensemble 0.988`; Ngoại kiểm `CQ500 AUC 0.949`, `PhysioNet-ICH 0.964` | [RSNA2019_1stPlace_Wang_Shen_NeuroImageClinical2021_PMC8377493.pdf](../docs/papers/RSNA2019_1stPlace_Wang_Shen_NeuroImageClinical2021_PMC8377493.pdf) |",
        "| **RADNet (Grewal et al., IEEE ISBI 2018)** | Tiền đề CNN 2D + RNN đọc chuỗi lát CT | Giảm báo động giả lát đơn nhờ ngữ cảnh 3D theo trục Z | [RADNet_ISBI2018_Grewal_et_al_arXiv1710.04934.pdf](../docs/papers/RADNet_ISBI2018_Grewal_et_al_arXiv1710.04934.pdf) |",
        "| **Qure.ai / CQ500 (Chilamkurthy et al., The Lancet 2018)** | Phát hiện đa nhãn 5 thể + CQ500 | Định hình chuẩn 5 thể (`EDH, SDH, SAH, IPH, IVH`) và bộ ngoại kiểm `CQ500` | [QureAI_CQ500_Lancet2018_Chilamkurthy_et_al_arXiv1803.05854.pdf](../docs/papers/QureAI_CQ500_Lancet2018_Chilamkurthy_et_al_arXiv1803.05854.pdf) |",
        "| **MICCAI INSTANCE 2022 #1 Dice (`NVIDIA NVAUTO` / Siddiquee, Myronenko et al., 2022)** | Phân đoạn ICH trên CT dị hướng 5mm (`INSTANCE 2022`) | `MONAI SegResNet 2D` (`init_filters=32`, 3 tầng Deep Supervision, đầu vào 3 lát / 3 cửa sổ / 9 kênh): 5-fold CV `Dice = 0.7959`; **Hidden Test Hạng 1 Dice = `0.721`** | [NVAUTO_INSTANCE2022_Siddiquee_Myronenko_arXiv2209.10648.pdf](../docs/papers/NVAUTO_INSTANCE2022_Siddiquee_Myronenko_arXiv2209.10648.pdf) |",
        "| **Tổng kết INSTANCE 2022 (Li et al., *MedIA* 2023)** | 13 đội chung kết trên 200 ca CT NCCT | Best Test `DSC = 72.06%` (`T2`), Team T1 (`Vegetable`) = `0.693`; chứng minh ổ máu nhỏ kéo giảm mạnh Dice | [INSTANCE_2022_Challenge_MedIA2023_Li_et_al_arXiv2301.03281.pdf](../docs/papers/INSTANCE_2022_Challenge_MedIA2023_Li_et_al_arXiv2301.03281.pdf) |",
        "| **Kiến trúc gốc `SegResNet` (Myronenko, BraTS 2018 #1)** | Phân đoạn u não 3D | Nền tảng encoder-decoder dư bất đối xứng dùng trong `MONAI SegResNet` và `SegResNetDS` | [SegResNet_BraTS2018_Myronenko_arXiv1810.11654.pdf](../docs/papers/SegResNet_BraTS2018_Myronenko_arXiv1810.11654.pdf) |",
        "| **Bộ dữ liệu chuẩn `BHSD 2023` (Wu et al., MICCAI MLMI 2023)** | Phân đoạn đa lớp 6 nhãn `0..5` trên BHSD | Table 1 3D Mean 5-class Dice (%): `UNETR 11.99` (`EDH 1.64`), `Swin UNETR 16.89` (`EDH 2.53`), `CoTr 27.43`, `nnFormer 29.19` (`EDH 0.00`), `nnU-Net 3D 29.44` (`EDH 4.81`) | [BHSD_2023_MICCAI_MLMI_Wu_et_al_arXiv2308.11298.pdf](../docs/papers/BHSD_2023_MICCAI_MLMI_Wu_et_al_arXiv2308.11298.pdf) |",
        "",
    ]
    return "\n".join(lines)


def generate_report_sync_block(cls_runs: list[dict[str, Any]], seg_runs: list[dict[str, Any]]) -> str:
    """Render concise comparison tables for insertion inside Report.md markers."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        SYNC_START_MARKER,
        f"_Được đồng bộ tự động lúc `{now_str}` từ `{len(cls_runs)}` gói Phân loại và `{len(seg_runs)}` gói Phân đoạn trong `results/experiments/`. Xem đầy đủ từng chỉ số và bảng chi tiết 5 thể tại [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md)._",
        "",
        "#### So sánh Các thuật toán Phân loại (`Classification`, 30 ca Test)",
        "",
    ]
    if cls_runs:
        lines.extend([
            "| Thử nghiệm | Nguồn | Backbone & Stage 2 | Slice Mean AUROC (6) | Case `Any_ICH` Sens | Case 4-Sub AUROC | Case 5-Sub AUROC |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
        ])
        for r in cls_runs:
            s2_lbl = "+ Bi-GRU" if r["use_stage2_seq"] else "Stage 1 only"
            lines.append(
                f"| `{r['experiment_name']}` | {r['source']} | `{r['backbone']}` ({s2_lbl}) | "
                f"**{_fmt_float(r['slice_mean_auroc_6'])}** | {_fmt_pct(r['case_any_ich_sens'])} | "
                f"**{_fmt_float(r['case_4sub_mean_auroc'])}** | {_fmt_float(r['case_5sub_mean_auroc'])} |"
            )
    else:
        lines.append("_Chưa có dữ liệu Phân loại._")

    lines.extend([
        "",
        "#### So sánh Các thuật toán Phân đoạn (`Segmentation 2D / 2.5D / 3D`, 30 ca Test)",
        "",
    ])
    if seg_runs:
        lines.extend([
            "| Thử nghiệm | Nguồn | Kiến trúc / Chiều | Whole Median Dice | Whole Mean Dice | Volume MAE (mL) | Pearson `r` | 5-Sub Macro Global |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in seg_runs:
            lines.append(
                f"| `{r['experiment_name']}` | {r['source']} | `{r['arch']}` / {r['dim_mode']} | "
                f"**{_fmt_float(r['whole_ich_median_dice'])}** | **{_fmt_float(r['whole_ich_mean_dice'])}** | "
                f"**{_fmt_float(r['volume_mae_ml'], 2)}** | **{_fmt_float(r['volume_pearson_r'])}** | "
                f"**{_fmt_float(r['subtype_macro_global_dice'])}** |"
            )
    else:
        lines.append("_Chưa có dữ liệu Phân đoạn._")

    lines.append(SYNC_END_MARKER)
    return "\n".join(lines)


def write_csv_summaries(output_dir: Path, cls_runs: list[dict[str, Any]], seg_runs: list[dict[str, Any]]) -> None:
    """Export flat CSV benchmark summaries for spreadsheets and slide plotting."""
    cls_csv = output_dir / "benchmark_summary_cls.csv"
    cls_fields = [
        "experiment_name", "source", "backbone", "use_stage2_seq", "selected_mode", "selected_agg",
        "slice_mean_auroc_6", "slice_any_ich_auroc", "case_any_ich_sens",
        "case_4sub_mean_auroc", "case_4sub_macro_f1", "case_5sub_mean_auroc", "case_5sub_macro_f1", "zip_name",
    ]
    with cls_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cls_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(cls_runs)

    seg_csv = output_dir / "benchmark_summary_seg.csv"
    seg_fields = [
        "experiment_name", "source", "arch", "dim_mode", "loss_type", "threshold", "min_cc_voxels",
        "whole_ich_median_dice", "whole_ich_mean_dice", "small_dice", "medium_dice", "large_dice",
        "median_hd95_mm", "volume_mae_ml", "volume_pearson_r", "subtype_macro_global_dice",
        "iph_dice", "sdh_dice", "ivh_dice", "sah_dice", "edh_dice", "zip_name",
    ]
    with seg_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=seg_fields, extrasaction="ignore")
        writer.writeheader()
        for r in seg_runs:
            row = dict(r)
            sg = r.get("sub_global_dice", {})
            row["iph_dice"] = sg.get("IPH")
            row["sdh_dice"] = sg.get("SDH")
            row["ivh_dice"] = sg.get("IVH")
            row["sah_dice"] = sg.get("SAH")
            row["edh_dice"] = sg.get("EDH")
            writer.writerow(row)


def sync_report_markdown(report_path: Path, sync_block: str) -> bool:
    """Replace content between AUTO-BENCHMARK markers in Report.md."""
    if not report_path.is_file():
        return False
    text = report_path.read_text(encoding="utf-8")
    start_idx = text.find(SYNC_START_MARKER)
    end_idx = text.find(SYNC_END_MARKER)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        return False
    new_text = text[:start_idx] + sync_block + text[end_idx + len(SYNC_END_MARKER) :]
    report_path.write_text(new_text, encoding="utf-8")
    return True


def run_aggregation(
    experiments_dir: Path,
    output_dir: Path,
    report_md: Path,
    sync_report: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Run full aggregation pipeline and write report files."""
    cls_runs, seg_runs = collect_experiments(experiments_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiments_dir": str(experiments_dir),
        "classification_runs": cls_runs,
        "segmentation_runs": seg_runs,
    }
    (output_dir / "benchmark_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_csv_summaries(output_dir, cls_runs, seg_runs)

    bench_md = generate_benchmark_markdown(cls_runs, seg_runs)
    (output_dir / "BENCHMARK_REPORT.md").write_text(bench_md, encoding="utf-8")

    synced = False
    if sync_report:
        sync_block = generate_report_sync_block(cls_runs, seg_runs)
        synced = sync_report_markdown(report_md, sync_block)

    return cls_runs, seg_runs, synced


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-dir", type=Path, default=DEFAULT_EXPERIMENTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-md", type=Path, default=DEFAULT_REPORT_MD)
    parser.add_argument("--sync-report", action="store_true", help="Update AUTO-BENCHMARK section in Report.md.")
    args = parser.parse_args(argv)

    cls_runs, seg_runs, synced = run_aggregation(
        experiments_dir=args.experiments_dir,
        output_dir=args.output_dir,
        report_md=args.report_md,
        sync_report=args.sync_report,
    )
    print(f"OK: aggregated {len(cls_runs)} classification + {len(seg_runs)} segmentation archives -> {args.output_dir / 'BENCHMARK_REPORT.md'}")
    if args.sync_report:
        print("OK: synced Report.md" if synced else "WARN: AUTO-BENCHMARK markers not found in Report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
