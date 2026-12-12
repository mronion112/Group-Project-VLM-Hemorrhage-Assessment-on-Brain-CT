"""Unit tests for the single canonical Block 3 evaluator (evaluate_block3.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from evaluate_block3 import CaseEvalRecord, evaluate_cohort, evaluate_go_nogo_gates  # noqa: E402
from postproc_and_metrics import CLS_LABEL_NAMES  # noqa: E402


def _make_record(
    case_id: str,
    is_normal: bool,
    gt_cls_slice: int | None,
    pred_sub_code: int | None,
    pred_vox_side: int,
    cls_case_prob: list[float],
    cls_any_pred: bool,
    cls_subs_pred: list[str],
    latency_s: float = 2.0,
) -> CaseEvalRecord:
    shape = (6, 20, 20)
    gt = np.zeros(shape, dtype=np.uint8)
    pred = np.zeros(shape, dtype=np.uint8)
    if gt_cls_slice is not None:
        gt[2:4, 5:10, 5:10] = gt_cls_slice
    if pred_sub_code is not None and pred_vox_side > 0:
        pred[2:4, 5 : 5 + pred_vox_side, 5 : 5 + pred_vox_side] = pred_sub_code

    y_case = np.zeros(6, dtype=int)
    if not is_normal:
        y_case[0] = 1
        y_case[4] = 1  # IPH if gt_cls_slice==2

    y_slice = np.zeros((6, 6), dtype=np.float32)
    if not is_normal:
        y_slice[2:4, 0] = 1.0
        y_slice[2:4, 4] = 1.0
    cls_sl_prob = np.tile(np.asarray(cls_case_prob, dtype=np.float64), (6, 1))

    return CaseEvalRecord(
        case_id=case_id,
        is_normal=is_normal,
        pred_zyx=pred,
        gt_zyx=None if is_normal else gt,
        spacing_zyx=(5.0, 1.0, 1.0),
        voxel_vol_mm3=5.0,
        y_case=y_case,
        cls_case_prob=np.asarray(cls_case_prob, dtype=np.float64),
        cls_any_pred=cls_any_pred,
        cls_subtypes_pred=cls_subs_pred,
        y_slice=y_slice,
        cls_slice_prob=cls_sl_prob,
        latency_s=latency_s,
    )


def test_evaluate_cohort_mixed_groups_and_gates():
    ths = {k: 0.5 for k in CLS_LABEL_NAMES}
    records = [
        # 3 diseased cases (IPH = mask class 2, cls col 4)
        _make_record("d1", False, 2, 2, 5, [0.95, 0.05, 0.05, 0.05, 0.90, 0.05], True, ["IPH"]),
        _make_record("d2", False, 2, 2, 5, [0.92, 0.05, 0.05, 0.05, 0.88, 0.05], True, ["IPH"]),
        _make_record("d3", False, 2, 2, 5, [0.91, 0.05, 0.05, 0.05, 0.85, 0.05], True, ["IPH"]),
        # 3 normal cases: n1 clean consistent, n2 cls_only FP, n3 seg_only FP (2x4x4 = 32 vox * 5 mm3 = 0.16 mL)
        _make_record("n1", True, None, None, 0, [0.05, 0.02, 0.02, 0.02, 0.02, 0.02], False, []),
        _make_record("n2", True, None, None, 0, [0.75, 0.02, 0.02, 0.02, 0.70, 0.02], True, ["IPH"]),
        _make_record("n3", True, None, 5, 4, [0.08, 0.02, 0.02, 0.02, 0.02, 0.02], False, [], latency_s=4.0),
    ]

    rep = evaluate_cohort(records, case_thresholds=ths, slice_thresholds=ths, peak_vram_gb=4.5)
    assert rep["num_total_cases"] == 6

    ga = rep["group_a_whole_ich"]
    assert ga["diseased"]["dice"]["mean"] == pytest.approx(1.0)
    assert ga["diseased"]["nsd_2mm"]["mean"] == pytest.approx(1.0)
    assert ga["diseased"]["rvd_unsigned"]["median"] == pytest.approx(0.0)
    assert ga["normal_scans"]["num_cases"] == 3
    assert ga["normal_scans"]["clean_zero_voxel_count"] == 2
    assert ga["normal_scans"]["seg_any_ich_specificity"] == pytest.approx(2.0 / 3.0, rel=1e-4)
    # Normal FP volumes: [0.0, 0.0, 32 * 5 / 1000 = 0.16 mL] -> mean = 0.16/3, max = 0.16
    assert ga["normal_scans"]["fp_vol_ml"]["max"] == pytest.approx(0.16)
    assert ga["normal_scans"]["fp_vol_ml"]["mean"] == pytest.approx(0.16 / 3.0, rel=1e-4)
    assert ga["normal_scans"]["lt_05ml_rate"] == pytest.approx(1.0)

    gb = rep["group_b_5subtype"]
    assert gb["per_subtype"]["IPH"]["mean_present_dice"] == pytest.approx(1.0)
    assert gb["per_subtype"]["SDH"]["normal_fp_case_count"] == 1

    gc = rep["group_c_classification"]
    assert gc["case_level"]["Any_ICH"]["auroc"] == pytest.approx(1.0)
    assert gc["case_level"]["Any_ICH"]["auprc"] == pytest.approx(1.0)
    assert gc["case_level"]["Any_ICH"]["specificity"] == pytest.approx(2.0 / 3.0, rel=1e-4)
    assert gc["slice_weighted_logloss"] is not None

    gd = rep["group_d_consistency_and_system"]
    assert gd["schema_v1_check_passed"] is True
    assert gd["diseased_only"]["any_conflict_count"] == 0
    assert gd["normal_only"]["status_counts"] == {
        "consistent": 1,
        "uncertain_presence": 0,
        "internal_mismatch": 0,
        "cls_only": 1,
        "seg_only": 1,
        "subtype_mismatch": 0,
    }
    assert gd["latency_max_s"] == pytest.approx(4.0)
    assert gd["peak_vram_gb"] == pytest.approx(4.5)

    # Go/No-Go: specificity 2/3 < 0.90 -> fails nb_val gate!
    gates = rep["go_nogo_gates"]
    assert gates["latency_ok"] is True
    assert gates["tier1_smoke_dice_ok"] is True
    assert gates["nb_val_cls_specificity_ok"] is False
    assert gates["all_required_passed"] is False

    # If threshold passes on all normal cases, gates must all pass.
    clean_records = [r for r in records if not (r.case_id in ("n2", "n3"))] + [
        _make_record("n2c", True, None, None, 0, [0.10, 0.02, 0.02, 0.02, 0.02, 0.02], False, []),
        _make_record("n3c", True, None, None, 0, [0.12, 0.02, 0.02, 0.02, 0.02, 0.02], False, []),
    ]
    rep_clean = evaluate_cohort(clean_records, case_thresholds=ths, slice_thresholds=ths)
    g_ok = evaluate_go_nogo_gates(rep_clean)
    assert g_ok["all_required_passed"] is True
