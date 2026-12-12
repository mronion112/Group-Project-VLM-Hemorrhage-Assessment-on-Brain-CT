"""Read-only baseline conflict and AUPRC audit across saved Block 3 Test results."""

from __future__ import annotations

import array
import csv
import gzip
import io
import json
import struct
import sys
import zipfile
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from consistency_check import SUBTYPES, assess_consistency  # noqa: E402

BLOCK3_ROOT = Path(__file__).resolve().parents[2]
P1_ZIP = BLOCK3_ROOT / "results" / "experiments" / "Block3_Part1_Classification_Results.zip"
P2_ZIP = BLOCK3_ROOT / "results" / "experiments" / "Block3_Part2_Segmentation_Results.zip"
OUT_JSON = BLOCK3_ROOT / "results" / "baseline_conflict_audit.json"

MASK_LABEL_MAP: dict[int, str] = {
    1: "EDH",
    2: "IPH",
    3: "IVH",
    4: "SAH",
    5: "SDH",
}


def read_sample_subtype_masks(z2: zipfile.ZipFile) -> dict[str, dict]:
    """Parse sample_test_masks/*_mask_subtype.nii.gz using stdlib only."""
    fmt_map = {2: "B", 4: "h", 8: "i", 16: "f", 64: "d", 256: "b", 512: "H"}
    results: dict[str, dict] = {}
    for member in sorted(z2.namelist()):
        if not (member.startswith("sample_test_masks/") and member.endswith("_mask_subtype.nii.gz")):
            continue
        case_id = Path(member).name.replace("_mask_subtype.nii.gz", "")
        raw = gzip.decompress(z2.read(member))
        if len(raw) < 348:
            raise ValueError(f"Corrupt NIfTI header in {member}: {len(raw)} bytes")

        endian = "<" if struct.unpack("<i", raw[:4])[0] == 348 else ">"
        if struct.unpack(f"{endian}i", raw[:4])[0] != 348:
            raise ValueError(f"Invalid NIfTI sizeof_hdr in {member}")

        dtype_code = struct.unpack(f"{endian}h", raw[70:72])[0]
        if dtype_code not in fmt_map:
            raise ValueError(f"Unsupported NIfTI dtype code {dtype_code} in {member}")
        vox_offset = max(352, int(struct.unpack(f"{endian}f", raw[108:112])[0]))
        dims = struct.unpack(f"{endian}8h", raw[40:56])[1:4]

        arr = array.array(fmt_map[dtype_code])
        arr.frombytes(raw[vox_offset:])
        if (endian == ">") != (sys.byteorder == "big"):
            arr.byteswap()

        voxel_counts: dict[str, int] = {}
        unexpected: set[int] = set()
        for val in arr:
            iv = int(round(val))
            if iv == 0:
                continue
            name = MASK_LABEL_MAP.get(iv)
            if name is None:
                unexpected.add(iv)
            else:
                voxel_counts[name] = voxel_counts.get(name, 0) + 1
        if unexpected:
            raise ValueError(f"Unexpected subtype label indices {sorted(unexpected)} in {member}")

        ordered_subs = [s for s in SUBTYPES if s in voxel_counts]
        results[case_id] = {
            "zip_member": member,
            "dims": list(dims),
            "dtype_code": dtype_code,
            "voxel_counts": {s: voxel_counts[s] for s in ordered_subs},
            "seg_subtypes_present": ordered_subs,
        }
    return results


def compute_binary_auroc(y_true: list[int], y_score: list[float]) -> float | None:
    """Compute exact Mann-Whitney U AUROC (handles ties by average rank)."""
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    paired = sorted(zip(y_score, y_true), key=lambda x: x[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(paired)
    while i < n:
        j = i + 1
        while j < n and paired[j][0] == paired[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            if paired[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_binary_auprc(y_true: list[int], y_score: list[float]) -> float | None:
    """Compute sklearn-compatible step Average Precision (AP); None if single-class."""
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    paired = sorted(zip(y_score, y_true), key=lambda x: x[0], reverse=True)
    tp = 0
    fp = 0
    ap = 0.0
    prev_recall = 0.0
    i = 0
    n = len(paired)
    while i < n:
        j = i + 1
        while j < n and paired[j][0] == paired[i][0]:
            j += 1
        for k in range(i, j):
            if paired[k][1] == 1:
                tp += 1
            else:
                fp += 1
        recall = tp / n_pos
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j
    return ap


def run_audit() -> dict:
    with zipfile.ZipFile(P1_ZIP) as z1:
        p1_rows = list(csv.DictReader(io.StringIO(z1.read("test_case_predictions.csv").decode("utf-8"))))
        p1_thresholds = json.loads(z1.read("locked_thresholds.json").decode("utf-8"))
        p1_summary = json.loads(z1.read("test_metrics_summary.json").decode("utf-8"))

    with zipfile.ZipFile(P2_ZIP) as z2:
        p2_rows = list(csv.DictReader(io.StringIO(z2.read("test_seg_per_case.csv").decode("utf-8"))))
        p2_postproc = json.loads(z2.read("locked_seg_postproc.json").decode("utf-8"))
        p2_summary = json.loads(z2.read("test_seg_summary.json").decode("utf-8"))
        sample_masks = read_sample_subtype_masks(z2)

    p1_by_id = {r["case_id"]: r for r in p1_rows}
    p2_by_id = {r["case_id"]: r for r in p2_rows}
    if set(p1_by_id) != set(p2_by_id):
        raise ValueError("Mismatched case_id sets between Part 1 and Part 2 test CSVs.")

    internal_any_neg_sub_pos: list[str] = []
    internal_any_pos_sub_none: list[str] = []
    cls_only_cases: list[str] = []
    seg_only_cases: list[str] = []
    consistent_presence_cases: list[str] = []

    proven_subtype_mismatch_cases: list[dict] = []
    suspected_gt_miss_disagreements: list[dict] = []
    per_case_records: list[dict] = []

    for cid in sorted(p1_by_id):
        r1 = p1_by_id[cid]
        r2 = p2_by_id[cid]

        cls_any = int(r1["pred_Any_ICH"]) == 1
        cls_subs = [s for s in SUBTYPES if int(r1[f"pred_{s}"]) == 1]
        pred_vol_ml = float(r2["pred_vol_ml"])
        seg_has_mask = pred_vol_ml > 0.0

        mask_info = sample_masks.get(cid)
        seg_subs = mask_info["seg_subtypes_present"] if mask_info is not None else None

        presence_check = assess_consistency(
            cls_any_ich=cls_any,
            cls_subtypes_present=cls_subs,
            seg_has_mask=seg_has_mask,
            seg_subtypes_present=seg_subs,
        )

        status = presence_check["status"]
        if status == "internal_mismatch":
            reason = presence_check["details"].get("reason")
            if reason == "any_neg_sub_pos":
                internal_any_neg_sub_pos.append(cid)
            elif reason == "any_pos_sub_none":
                internal_any_pos_sub_none.append(cid)
        elif status == "cls_only":
            cls_only_cases.append(cid)
        elif status == "seg_only":
            seg_only_cases.append(cid)
        elif status == "consistent":
            consistent_presence_cases.append(cid)

        case_proven_evidence: list[dict] = []
        case_suspected_gt_miss: list[dict] = []

        if mask_info is not None and status == "subtype_mismatch":
            case_proven_evidence.append(
                {
                    "source": "saved_nifti_mask",
                    "zip_member": mask_info["zip_member"],
                    "seg_voxel_counts": mask_info["voxel_counts"],
                    "cls_only_subtypes": presence_check["details"]["cls_only_subtypes"],
                    "seg_only_subtypes": presence_check["details"]["seg_only_subtypes"],
                    "shared_subtypes": presence_check["details"]["shared_subtypes"],
                }
            )

        # CSV cannot prove |Pred_s| == 0 when dice_s == 0.0 (only zero GT overlap).
        # However, dice_s > 0.0 with cls_pred_s == False mathematically proves |Pred_s| > 0.
        for s in SUBTYPES:
            raw_dice = r2.get(f"dice_{s}", "")
            if raw_dice == "":
                continue
            d_val = float(raw_dice)
            cls_pred_s = int(r1[f"pred_{s}"]) == 1
            if not cls_pred_s and d_val > 0.0 and mask_info is None:
                case_proven_evidence.append(
                    {
                        "source": "csv_positive_gt_dice_with_negative_cls",
                        "subtype": s,
                        "cls_pred": False,
                        "seg_gt_dice": d_val,
                        "proof": "dice > 0 strictly implies |Pred_s| > 0",
                    }
                )
            elif cls_pred_s and d_val == 0.0 and mask_info is None:
                case_suspected_gt_miss.append(
                    {
                        "source": "csv_seg_gt_overlap_zero",
                        "subtype": s,
                        "cls_pred": True,
                        "seg_gt_dice": 0.0,
                        "status": "seg_gt_overlap_zero",
                        "note": (
                            "Seg had zero Dice overlap with GT for this subtype; whether Seg "
                            "predicted 0 voxels or mislocalized requires .pth re-inference in Step 3A."
                        ),
                    }
                )

        if case_proven_evidence:
            proven_subtype_mismatch_cases.append({"case_id": cid, "evidence": case_proven_evidence})
        elif case_suspected_gt_miss:
            suspected_gt_miss_disagreements.append({"case_id": cid, "flags": case_suspected_gt_miss})

        per_case_records.append(
            {
                "case_id": cid,
                "cls_any_ich": cls_any,
                "cls_subtypes_pred": cls_subs,
                "seg_pred_vol_ml": pred_vol_ml,
                "seg_whole_ich_dice": float(r2["whole_ich_dice_3d"]),
                "saved_mask_subtypes": seg_subs,
                "saved_mask_voxel_counts": mask_info["voxel_counts"] if mask_info is not None else None,
                "consistency_status": status,
                "consistency_details": presence_check["details"],
                "proven_subtype_mismatch": case_proven_evidence,
                "suspected_gt_miss_disagreements": case_suspected_gt_miss,
            }
        )

    cls_metrics_from_csv = {}
    for label in ("Any_ICH",) + SUBTYPES:
        y_true = [int(p1_by_id[cid][f"gt_{label}"]) for cid in sorted(p1_by_id)]
        y_score = [float(p1_by_id[cid][f"prob_{label}"]) for cid in sorted(p1_by_id)]
        auroc_csv = compute_binary_auroc(y_true, y_score)
        auprc_csv = compute_binary_auprc(y_true, y_score)
        ref = p1_summary["case_level"].get(label, {})
        cls_metrics_from_csv[label] = {
            "support_pos": sum(y_true),
            "support_total": len(y_true),
            "case_auroc_csv": auroc_csv,
            "case_auprc_csv": auprc_csv,
            "case_auroc_summary_json": ref.get("auroc"),
            "case_auprc_summary_json": ref.get("auprc"),
        }

    total_cases = len(p1_by_id)
    n_presence_or_internal_conflicts = (
        len(internal_any_neg_sub_pos)
        + len(internal_any_pos_sub_none)
        + len(cls_only_cases)
        + len(seg_only_cases)
    )
    proven_ids = {item["case_id"] for item in proven_subtype_mismatch_cases}
    suspected_ids = {item["case_id"] for item in suspected_gt_miss_disagreements}
    presence_or_internal_ids = (
        set(internal_any_neg_sub_pos)
        | set(internal_any_pos_sub_none)
        | set(cls_only_cases)
        | set(seg_only_cases)
    )
    all_observed_or_suspected_ids = presence_or_internal_ids | proven_ids | suspected_ids

    return {
        "audit_scope": {
            "num_test_cases": total_cases,
            "num_saved_nifti_subtype_masks_parsed": len(sample_masks),
            "part1_zip": str(P1_ZIP.relative_to(BLOCK3_ROOT)),
            "part2_zip": str(P2_ZIP.relative_to(BLOCK3_ROOT)),
            "part1_thresholds": p1_thresholds,
            "part2_postproc": p2_postproc,
            "limitation_note": (
                "All 3 saved NIfTI masks in sample_test_masks/*_mask_subtype.nii.gz inside Part 2 "
                "ZIP were parsed directly. For the remaining 27 test cases, test_seg_per_case.csv "
                "only records dice_<SUB> on GT-present subtypes, and dice_s == 0.0 proves zero GT "
                "overlap rather than zero predicted voxels; full 30-case subtype mismatch enumeration "
                "requires .pth re-inference in Step 3A."
            ),
        },
        "conflict_summary": {
            "internal_mismatch_any_neg_sub_pos": {
                "count": len(internal_any_neg_sub_pos),
                "case_ids": internal_any_neg_sub_pos,
            },
            "internal_mismatch_any_pos_sub_none": {
                "count": len(internal_any_pos_sub_none),
                "case_ids": internal_any_pos_sub_none,
            },
            "cls_only_cases": {
                "count": len(cls_only_cases),
                "case_ids": cls_only_cases,
            },
            "seg_only_cases": {
                "count": len(seg_only_cases),
                "case_ids": seg_only_cases,
            },
            "consistent_presence_cases_count": len(consistent_presence_cases),
            "presence_or_internal_conflict_count": n_presence_or_internal_conflicts,
            "presence_or_internal_conflict_rate": round(n_presence_or_internal_conflicts / total_cases, 6),
            "proven_subtype_mismatch_cases": {
                "count": len(proven_subtype_mismatch_cases),
                "rate_lower_bound": round(len(proven_subtype_mismatch_cases) / total_cases, 6),
                "cases": proven_subtype_mismatch_cases,
            },
            "suspected_gt_miss_disagreements": {
                "count": len(suspected_gt_miss_disagreements),
                "rate": round(len(suspected_gt_miss_disagreements) / total_cases, 6),
                "cases": suspected_gt_miss_disagreements,
            },
            "any_observed_conflict_or_miss_lower_bound": {
                "count": len(all_observed_or_suspected_ids),
                "rate": round(len(all_observed_or_suspected_ids) / total_cases, 6),
                "case_ids": sorted(all_observed_or_suspected_ids),
            },
        },
        "classification_auroc_auprc_case_level": cls_metrics_from_csv,
        "segmentation_legacy_summary": p2_summary["summary"],
        "per_case": per_case_records,
    }


def main() -> int:
    report = run_audit()
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    cs = report["conflict_summary"]
    total = report["audit_scope"]["num_test_cases"]
    print(f"Wrote {OUT_JSON}")
    print(
        f"Cases: {total} | "
        f"internal_any_neg_sub_pos={cs['internal_mismatch_any_neg_sub_pos']['count']} | "
        f"internal_any_pos_sub_none={cs['internal_mismatch_any_pos_sub_none']['count']} | "
        f"cls_only={cs['cls_only_cases']['count']} | "
        f"seg_only={cs['seg_only_cases']['count']} | "
        f"proven_subtype_mismatch={cs['proven_subtype_mismatch_cases']['count']}/{total} | "
        f"suspected_gt_miss={cs['suspected_gt_miss_disagreements']['count']}/{total} | "
        f"any_observed_or_miss_lower_bound={cs['any_observed_conflict_or_miss_lower_bound']['count']}/{total}"
    )
    for label, vals in report["classification_auroc_auprc_case_level"].items():
        print(
            f"  {label:<8s} pos={vals['support_pos']:2d} | "
            f"AUROC={vals['case_auroc_csv']} | AUPRC={vals['case_auprc_csv']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
