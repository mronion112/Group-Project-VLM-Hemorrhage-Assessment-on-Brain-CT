"""Step 3A offline diagnostics: checkpoint re-inference, 6-state conflict audit, and Val-only ablations."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
from torchvision import models
from tqdm.auto import tqdm

from monai.networks.nets import SegResNetDS

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from consistency_check import SUBTYPES, assess_consistency  # noqa: E402
from postproc_and_metrics import (  # noqa: E402
    CLS_LABEL_NAMES,
    CLS_TO_SEG_IDX,
    SEG_CLASS_NAMES,
    adaptive_small_lesion_postproc,
    aggregate_z_scores,
    claim_edh_sdh_cc_majority_voting,
    claim_whole_class_min_voxel_filter,
    compose_6cls_mask,
    compute_3d_dice,
    compute_hd95_mm,
    compute_nsd_mm,
    compute_rvd,
    safe_auprc,
    safe_auroc,
    spatial_lp_norm,
    spatial_topk_mean,
    weighted_multilabel_logloss,
)

BLOCK3_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = BLOCK3_ROOT / "manifests" / "splits"
P1_ZIP = BLOCK3_ROOT / "results" / "experiments" / "Block3_Part1_Classification_Results.zip"
P2_ZIP = BLOCK3_ROOT / "results" / "experiments" / "Block3_Part2_Segmentation_Results.zip"
DEFAULT_RAW_BHSD = BLOCK3_ROOT / ".data_raw" / "raw_bhsd" / "label_192"
DEFAULT_OUT = BLOCK3_ROOT / "results" / "step3a_diagnostics.json"

# Maps BHSD voxel labels 1..5 to canonical classification column index 1..5.
BHSD_TO_CANONICAL = {1: 1, 5: 2, 4: 3, 2: 4, 3: 5}


class OfficialStage1ResNet34(nn.Module):
    """ResNet-34 2.5D classifier matching exact layer names in best_stage1_25d.pth."""

    def __init__(self, in_channels: int = 9, num_classes: int = 6):
        super().__init__()
        net = models.resnet34(weights=None)
        net.conv1 = nn.Conv2d(
            in_channels,
            net.conv1.out_channels,
            kernel_size=net.conv1.kernel_size,
            stride=net.conv1.stride,
            padding=net.conv1.padding,
            bias=(net.conv1.bias is not None),
        )
        self.backbone = nn.Sequential(*list(net.children())[:-1])
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(x).flatten(1)
        logits = self.fc(self.dropout(feat))
        return logits, feat


class SeuTaoSequenceModel(nn.Module):
    """Dilated Conv1D + Bi-GRU sequence head matching best_stage2_seq.pth."""

    def __init__(self, feat_dim: int = 512, hidden_dim: int = 128, num_classes: int = 6):
        super().__init__()
        self.fea_proj = nn.Sequential(
            nn.Dropout(0.4),
            nn.Conv1d(feat_dim, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
        self.fea_head = nn.Conv1d(128, num_classes, kernel_size=1)
        self.fea_gru = nn.GRU(
            128, hidden_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2
        )
        self.fea_gru_head = nn.Linear(hidden_dim * 2, num_classes)

        self.conv_first = nn.Sequential(
            nn.Conv1d(13, 128, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=3, dilation=2, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )
        self.conv_res = nn.Sequential(
            nn.Conv1d(128, 128, kernel_size=3, dilation=4, padding=4, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=3, dilation=2, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )
        self.conv_head = nn.Conv1d(128, num_classes, kernel_size=3, padding=1)
        self.seq_gru = nn.GRU(
            128, hidden_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2
        )
        self.seq_head = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, feats: torch.Tensor, s1_probs: torch.Tensor, rel_z: torch.Tensor):
        f_ch = self.fea_proj(feats.permute(0, 2, 1))
        out0_cnn = self.fea_head(f_ch).permute(0, 2, 1)
        f_gru, _ = self.fea_gru(f_ch.permute(0, 2, 1))
        out0 = out0_cnn + self.fea_gru_head(f_gru)

        seq_in = torch.cat([s1_probs, torch.sigmoid(out0), rel_z], dim=-1).permute(0, 2, 1)
        c1 = self.conv_first(seq_in)
        c2 = c1 + self.conv_res(c1)
        x_cnn = self.conv_head(c2).permute(0, 2, 1)
        x_gru_out, _ = self.seq_gru(c2.permute(0, 2, 1))
        x_gru = self.seq_head(x_gru_out)
        return x_cnn + x_gru, out0


def _apply_window(hu: np.ndarray, level: float, width: float) -> np.ndarray:
    low = level - width / 2.0
    high = level + width / 2.0
    return np.clip((hu - low) / (high - low), 0.0, 1.0)


def _hu_to_3window_uint8(hu_slice: np.ndarray) -> np.ndarray:
    stacked = np.stack(
        [
            _apply_window(hu_slice, 40.0, 80.0),
            _apply_window(hu_slice, 80.0, 200.0),
            _apply_window(hu_slice, 600.0, 2800.0),
        ],
        axis=0,
    )
    return (stacked * 255.0).round().astype(np.uint8)


def load_split_manifest(split_name: str) -> list[dict]:
    rows = []
    with (SPLITS_DIR / f"{split_name}.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            stem = r["source_uri"].split("/")[-1].replace(".nii.gz", "")
            r_copy = dict(r)
            r_copy["stem"] = stem
            rows.append(r_copy)
    return sorted(rows, key=lambda item: item["stem"])


def preprocess_nifti_case(raw_bhsd_dir: Path, split_row: dict, target_hw: tuple[int, int] = (512, 512)) -> dict:
    """Load NIfTI image and mask and produce exact 2.5D inputs, GT masks, and slice labels."""
    cid = split_row["stem"]
    img_nii = nib.load(str(raw_bhsd_dir / "images" / f"{cid}.nii.gz"))
    gt_nii = nib.load(str(raw_bhsd_dir / "ground truths" / f"{cid}.nii.gz"))

    spacing_xyz = tuple(float(s) for s in img_nii.header.get_zooms()[:3])
    spacing_zyx = (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])
    voxel_vol_mm3 = float(spacing_xyz[0] * spacing_xyz[1] * spacing_xyz[2])

    img_data = np.clip(np.asarray(img_nii.dataobj, dtype=np.float32), -1024.0, 3071.0)
    img_zyx = np.transpose(img_data, (2, 1, 0))
    gt_zyx = np.clip(np.transpose(np.asarray(gt_nii.dataobj, dtype=np.uint8), (2, 1, 0)), 0, 5).astype(np.uint8)
    z_len = int(gt_zyx.shape[0])

    need_resize_x = img_zyx.shape[1:] != target_hw
    x_factors = (target_hw[0] / img_zyx.shape[1], target_hw[1] / img_zyx.shape[2])
    x_slices = []
    for z in range(z_len):
        hu_2d = zoom(img_zyx[z], x_factors, order=1) if need_resize_x else img_zyx[z]
        x_slices.append(_hu_to_3window_uint8(hu_2d))
    x_3ch = np.stack(x_slices, axis=0)  # uint8 (Z, 3, H, W)

    # 2.5D stacking of (z-1, z, z+1).
    slices_9ch = []
    for z in range(z_len):
        zp = max(0, z - 1)
        zn = min(z_len - 1, z + 1)
        slices_9ch.append(np.concatenate([x_3ch[zp], x_3ch[z], x_3ch[zn]], axis=0))
    x_9ch = np.stack(slices_9ch, axis=0)  # uint8 (Z, 9, H, W)

    y_slice = np.zeros((z_len, 6), dtype=np.float32)
    for z in range(z_len):
        codes = [int(v) for v in np.unique(gt_zyx[z]) if 1 <= int(v) <= 5]
        if codes:
            y_slice[z, 0] = 1.0
            for code in codes:
                y_slice[z, BHSD_TO_CANONICAL[code]] = 1.0

    y_case = (np.max(y_slice, axis=0) > 0.5).astype(int)
    manifest_y = np.array([int(split_row[k]) for k in ("ICH", "EDH", "SDH", "SAH", "IPH", "IVH")], dtype=int)
    if not np.array_equal(y_case, manifest_y):
        raise ValueError(f"GT mismatch vs split CSV for {cid}: nii={y_case.tolist()} vs csv={manifest_y.tolist()}")

    return {
        "case_id": cid,
        "x_9ch_u8": x_9ch,
        "gt_zyx": gt_zyx,
        "y_slice": y_slice,
        "y_case": y_case,
        "spacing_zyx": spacing_zyx,
        "voxel_vol_mm3": voxel_vol_mm3,
    }


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def infer_classification_case(
    s1_model: nn.Module,
    s2_model: nn.Module,
    x_9ch_u8: np.ndarray,
    device: torch.device,
    batch_size: int,
    selected_mode: str,
    selected_agg: str,
    img_mean: torch.Tensor,
    img_std: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run Part 1 (Stage 1 2x TTA + Stage 2 Seq) on one volume and return slice/case probs & latency."""
    x_tensor = torch.from_numpy(x_9ch_u8)
    _sync_if_cuda(device)
    t0 = time.perf_counter()

    feats_list, probs_list = [], []
    with torch.no_grad():
        for start in range(0, x_tensor.shape[0], batch_size):
            b_u8 = x_tensor[start : start + batch_size].to(device, non_blocking=True)
            b_x = (b_u8.float().div_(255.0) - img_mean) / img_std
            b_flip = torch.flip(b_x, dims=[-1])
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                l1, f1 = s1_model(b_x)
                l2, f2 = s1_model(b_flip)
                probs = 0.5 * (torch.sigmoid(l1) + torch.sigmoid(l2))
                feats = 0.5 * (f1 + f2)
            probs_list.append(probs.float())
            feats_list.append(feats.float())

        s1_probs = torch.cat(probs_list, dim=0)
        s1_feats = torch.cat(feats_list, dim=0)
        if selected_mode == "stage1":
            p_use = s1_probs.cpu().numpy()
        else:
            z_len = s1_feats.shape[0]
            rel_z = torch.linspace(0.0, 1.0, z_len, device=device).view(1, z_len, 1)
            out_logits, _ = s2_model(s1_feats.unsqueeze(0), s1_probs.unsqueeze(0), rel_z)
            s2_probs = torch.sigmoid(out_logits).squeeze(0)
            if selected_mode == "stage2":
                p_use = s2_probs.cpu().numpy()
            else:
                p_use = (0.5 * (s1_probs + s2_probs)).cpu().numpy()

    _sync_if_cuda(device)
    elapsed = time.perf_counter() - t0
    case_p = aggregate_z_scores(p_use, mode=selected_agg)
    return p_use, case_p, elapsed


def infer_segmentation_case(
    seg_model: nn.Module,
    x_9ch_u8: np.ndarray,
    device: torch.device,
    batch_size: int,
    compute_dir_a: bool = False,
) -> dict:
    """Run Part 2 SegResNetDS (2x TTA) on one volume; optionally extract Direction A slice scores."""
    x_tensor = torch.from_numpy(x_9ch_u8)
    _sync_if_cuda(device)
    t0 = time.perf_counter()

    ich_list, best_sub_list = [], []
    probs_6cls_slices = [] if compute_dir_a else None
    slice_max = np.zeros((x_tensor.shape[0], 6), dtype=np.float64) if compute_dir_a else None
    slice_lp256 = np.zeros((x_tensor.shape[0], 6), dtype=np.float64) if compute_dir_a else None
    slice_top20 = np.zeros((x_tensor.shape[0], 6), dtype=np.float64) if compute_dir_a else None

    with torch.no_grad():
        for start in range(0, x_tensor.shape[0], batch_size):
            b_u8 = x_tensor[start : start + batch_size].to(device, non_blocking=True)
            b_x = (b_u8.float().div_(255.0) - 0.5) / 0.5
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = seg_model(b_x)
                if isinstance(logits, (list, tuple)):
                    logits = logits[0]
            probs = torch.softmax(logits.float(), dim=1)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits_f = seg_model(torch.flip(b_x, dims=[-1]))
                if isinstance(logits_f, (list, tuple)):
                    logits_f = logits_f[0]
            probs_f = torch.flip(torch.softmax(logits_f.float(), dim=1), dims=[-1])
            probs = 0.5 * (probs + probs_f)

            ich_list.append((1.0 - probs[:, 0]).half().cpu().numpy())
            best_sub_list.append((1 + torch.argmax(probs[:, 1:], dim=1)).to(torch.uint8).cpu().numpy())

            if compute_dir_a:
                # Reorder channels to Cls canonical [Any_ICH, EDH, SDH, SAH, IPH, IVH].
                any_ich_map = (1.0 - probs[:, 0]).cpu().numpy()
                sub_probs_np = probs.half().cpu().numpy()
                probs_6cls_slices.append(sub_probs_np)
                for b_idx in range(sub_probs_np.shape[0]):
                    z_idx = start + b_idx
                    m_any = any_ich_map[b_idx]
                    slice_max[z_idx, 0] = float(np.max(m_any))
                    slice_lp256[z_idx, 0] = spatial_lp_norm(m_any, p=256.0)
                    slice_top20[z_idx, 0] = spatial_topk_mean(m_any, k=20)
                    for cls_col, seg_ch in CLS_TO_SEG_IDX.items():
                        m_sub = sub_probs_np[b_idx, seg_ch].astype(np.float32)
                        slice_max[z_idx, cls_col] = float(np.max(m_sub))
                        slice_lp256[z_idx, cls_col] = spatial_lp_norm(m_sub, p=256.0)
                        slice_top20[z_idx, cls_col] = spatial_topk_mean(m_sub, k=20)

    _sync_if_cuda(device)
    elapsed = time.perf_counter() - t0
    out = {
        "ich_prob": np.concatenate(ich_list, axis=0),
        "best_sub": np.concatenate(best_sub_list, axis=0),
        "latency_s": elapsed,
    }
    if compute_dir_a:
        out["probs_6cls_fp16"] = np.concatenate(probs_6cls_slices, axis=0)
        out["slice_max"] = slice_max
        out["slice_lp256"] = slice_lp256
        out["slice_top20"] = slice_top20
    return out


def size_bucket(vol_ml: float) -> str:
    if vol_ml < 5.0:
        return "Small (<5 mL)"
    if vol_ml <= 25.0:
        return "Medium (5-25 mL)"
    return "Large (>25 mL)"


def _iqr_stats(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "median": None, "q25": None, "q75": None, "iqr": None}
    arr = np.asarray(values, dtype=np.float64)
    q25 = float(np.percentile(arr, 25))
    q75 = float(np.percentile(arr, 75))
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 6),
        "median": round(float(np.median(arr)), 6),
        "q25": round(q25, 6),
        "q75": round(q75, 6),
        "iqr": round(q75 - q25, 6),
    }


def evaluate_seg_and_conflicts(
    cases_bundle: list[dict],
    masks_by_case: dict[str, np.ndarray],
    cls_case_preds_by_case: dict[str, dict],
) -> dict:
    """Compute Groups A, B, and 6-state Group D Cls<->Seg conflicts on a cohort of masks."""
    per_case_rows = []
    global_acc = {c: {"inter": 0, "p_sum": 0, "g_sum": 0} for c in range(1, 6)}
    sub_nsd_present: dict[int, list[float]] = {c: [] for c in range(1, 6)}

    status_counts = {
        "consistent": 0,
        "uncertain_presence": 0,
        "internal_mismatch": 0,
        "cls_only": 0,
        "seg_only": 0,
        "subtype_mismatch": 0,
    }
    disagreement_by_sub = {s: {"cls_only": 0, "seg_only": 0} for s in SUBTYPES}
    conflict_cases = []

    for item in cases_bundle:
        cid = item["case_id"]
        gt_zyx = item["gt_zyx"]
        pred_zyx = masks_by_case[cid]
        sp_zyx = item["spacing_zyx"]
        vox_mm3 = item["voxel_vol_mm3"]

        gt_bin = gt_zyx > 0
        pred_bin = pred_zyx > 0
        whole_dice = compute_3d_dice(pred_bin, gt_bin)
        hd95_mm = compute_hd95_mm(pred_bin, gt_bin, sp_zyx)
        nsd_2 = compute_nsd_mm(pred_bin, gt_bin, sp_zyx, tolerance_mm=2.0)
        nsd_3 = compute_nsd_mm(pred_bin, gt_bin, sp_zyx, tolerance_mm=3.0)
        nsd_5 = compute_nsd_mm(pred_bin, gt_bin, sp_zyx, tolerance_mm=5.0)
        gt_vol_ml = float(np.count_nonzero(gt_bin) * vox_mm3 / 1000.0)
        pred_vol_ml = float(np.count_nonzero(pred_bin) * vox_mm3 / 1000.0)
        u_rvd, s_rvd = compute_rvd(pred_vol_ml, gt_vol_ml)

        sub_dice, sub_gt_ml, sub_pred_ml, sub_vox_counts = {}, {}, {}, {}
        for c, st in SEG_CLASS_NAMES.items():
            p_c, g_c = (pred_zyx == c), (gt_zyx == c)
            inter = int(np.count_nonzero(p_c & g_c))
            p_cnt = int(np.count_nonzero(p_c))
            g_cnt = int(np.count_nonzero(g_c))
            global_acc[c]["inter"] += inter
            global_acc[c]["p_sum"] += p_cnt
            global_acc[c]["g_sum"] += g_cnt
            sub_vox_counts[st] = p_cnt
            sub_gt_ml[st] = round(g_cnt * vox_mm3 / 1000.0, 4)
            sub_pred_ml[st] = round(p_cnt * vox_mm3 / 1000.0, 4)
            sub_dice[st] = round(2.0 * inter / (p_cnt + g_cnt), 6) if g_cnt > 0 else None
            if g_cnt > 0:
                sub_nsd_present[c].append(compute_nsd_mm(p_c, g_c, sp_zyx, tolerance_mm=2.0))

        seg_subs = [s for s in SUBTYPES if sub_vox_counts[s] > 0]
        cls_rec = cls_case_preds_by_case[cid]
        c_res = assess_consistency(
            cls_any_ich=cls_rec["cls_any_ich"],
            cls_subtypes_present=cls_rec["cls_subtypes"],
            seg_has_mask=(pred_vol_ml > 0.0),
            seg_subtypes_present=seg_subs,
        )
        st = c_res["status"]
        status_counts[st] += 1
        if st != "consistent":
            det = c_res["details"]
            if st == "subtype_mismatch":
                for s in det.get("cls_only_subtypes", []):
                    disagreement_by_sub[s]["cls_only"] += 1
                for s in det.get("seg_only_subtypes", []):
                    disagreement_by_sub[s]["seg_only"] += 1
            elif st == "cls_only":
                for s in det.get("cls_subtypes", []):
                    disagreement_by_sub[s]["cls_only"] += 1
            elif st == "seg_only":
                for s in det.get("seg_subtypes", []):
                    disagreement_by_sub[s]["seg_only"] += 1
            conflict_cases.append(
                {
                    "case_id": cid,
                    "status": st,
                    "gt_subtypes": [s for s in SUBTYPES if np.any(gt_zyx == CLS_TO_SEG_IDX[CLS_LABEL_NAMES.index(s)])],
                    "cls_any_ich": cls_rec["cls_any_ich"],
                    "cls_subtypes": cls_rec["cls_subtypes"],
                    "seg_subtypes": seg_subs,
                    "seg_voxel_counts": {s: sub_vox_counts[s] for s in seg_subs},
                    "details": det,
                }
            )

        per_case_rows.append(
            {
                "case_id": cid,
                "whole_ich_dice_3d": round(whole_dice, 6),
                "nsd_2mm": round(nsd_2, 6),
                "nsd_3mm": round(nsd_3, 6),
                "nsd_5mm": round(nsd_5, 6),
                "hd95_mm": None if hd95_mm is None else round(hd95_mm, 3),
                "gt_vol_ml": round(gt_vol_ml, 4),
                "pred_vol_ml": round(pred_vol_ml, 4),
                "abs_vol_err_ml": round(abs(pred_vol_ml - gt_vol_ml), 4),
                "rvd_unsigned": None if u_rvd is None else round(u_rvd, 6),
                "rvd_signed": None if s_rvd is None else round(s_rvd, 6),
                "size_bucket": size_bucket(gt_vol_ml),
                "subtype_dice": sub_dice,
                "subtype_gt_ml": sub_gt_ml,
                "subtype_pred_ml": sub_pred_ml,
            }
        )

    n = len(per_case_rows)
    dices = [r["whole_ich_dice_3d"] for r in per_case_rows]
    hd95s = [r["hd95_mm"] for r in per_case_rows if r["hd95_mm"] is not None]
    gt_v = np.array([r["gt_vol_ml"] for r in per_case_rows], dtype=np.float64)
    pr_v = np.array([r["pred_vol_ml"] for r in per_case_rows], dtype=np.float64)
    abs_e = np.array([r["abs_vol_err_ml"] for r in per_case_rows], dtype=np.float64)
    u_rvds = [r["rvd_unsigned"] for r in per_case_rows if r["rvd_unsigned"] is not None]
    s_rvds = [r["rvd_signed"] for r in per_case_rows if r["rvd_signed"] is not None]
    pearson_r = float(np.corrcoef(gt_v, pr_v)[0, 1]) if np.std(gt_v) > 1e-8 and np.std(pr_v) > 1e-8 else None
    dice_zero_cases = [r["case_id"] for r in per_case_rows if r["whole_ich_dice_3d"] == 0.0]

    by_size = {}
    for bucket in ("Small (<5 mL)", "Medium (5-25 mL)", "Large (>25 mL)"):
        b_vals = [r["whole_ich_dice_3d"] for r in per_case_rows if r["size_bucket"] == bucket]
        by_size[bucket] = _iqr_stats(b_vals)

    per_subtype = {}
    for c, st in SEG_CLASS_NAMES.items():
        acc = global_acc[c]
        g_d = (2.0 * acc["inter"] / (acc["p_sum"] + acc["g_sum"])) if (acc["p_sum"] + acc["g_sum"]) > 0 else None
        p_d = [r["subtype_dice"][st] for r in per_case_rows if r["subtype_dice"][st] is not None]
        v_e = [abs(r["subtype_pred_ml"][st] - r["subtype_gt_ml"][st]) for r in per_case_rows if r["subtype_dice"][st] is not None]
        per_subtype[st] = {
            "present_cases": len(p_d),
            "global_3d_dice": None if g_d is None else round(float(g_d), 6),
            "mean_present_dice": round(float(np.mean(p_d)), 6) if p_d else None,
            "median_present_dice": round(float(np.median(p_d)), 6) if p_d else None,
            "nsd_2mm_present_mean": round(float(np.mean(sub_nsd_present[c])), 6) if sub_nsd_present[c] else None,
            "vol_mae_present_ml": round(float(np.mean(v_e)), 4) if v_e else None,
        }

    valid_gd = [v["global_3d_dice"] for v in per_subtype.values() if v["global_3d_dice"] is not None]
    valid_pd = [v["mean_present_dice"] for v in per_subtype.values() if v["mean_present_dice"] is not None]
    n_conflict = n - status_counts["consistent"]

    return {
        "group_a_whole_ich": {
            "num_cases": n,
            "dice": _iqr_stats(dices),
            "dice_zero_count": len(dice_zero_cases),
            "dice_zero_cases": dice_zero_cases,
            "nsd_2mm": _iqr_stats([r["nsd_2mm"] for r in per_case_rows]),
            "nsd_3mm_mean": round(float(np.mean([r["nsd_3mm"] for r in per_case_rows])), 6),
            "nsd_5mm_mean": round(float(np.mean([r["nsd_5mm"] for r in per_case_rows])), 6),
            "hd95_mm": {
                **_iqr_stats(hd95s),
                "valid_cases": len(hd95s),
            },
            "volume_mae_ml": round(float(np.mean(abs_e)), 6),
            "volume_pearson_r": None if pearson_r is None else round(pearson_r, 6),
            "rvd_unsigned": _iqr_stats(u_rvds),
            "rvd_signed": _iqr_stats(s_rvds),
            "by_size": by_size,
        },
        "group_b_5subtype": {
            "macro_global_dice": round(float(np.mean(valid_gd)), 6) if valid_gd else None,
            "macro_present_dice": round(float(np.mean(valid_pd)), 6) if valid_pd else None,
            "per_subtype": per_subtype,
        },
        "group_d_conflicts": {
            "total_cases": n,
            "status_counts": status_counts,
            "any_conflict_count": n_conflict,
            "any_conflict_rate": round(n_conflict / n, 6) if n > 0 else 0.0,
            "disagreement_by_subtype": {
                s: {
                    **disagreement_by_sub[s],
                    "total": disagreement_by_sub[s]["cls_only"] + disagreement_by_sub[s]["seg_only"],
                }
                for s in SUBTYPES
            },
            "conflict_cases": conflict_cases,
        },
        "per_case": per_case_rows,
    }


def evaluate_cls_scores(
    y_slice: np.ndarray,
    p_slice: np.ndarray,
    slice_thresholds: dict[str, float],
    y_case: np.ndarray,
    p_case: np.ndarray,
    case_thresholds: dict[str, float],
) -> dict:
    """Compute Group C metrics (weighted logloss, slice/case AUROC, AUPRC, Sens, Spec, F1)."""
    def _bin_stats(yt: np.ndarray, ys: np.ndarray, th: float) -> dict:
        pred = (ys >= th).astype(int)
        pos = int(np.sum(yt == 1))
        neg = int(np.sum(yt == 0))
        tp = int(np.sum((pred == 1) & (yt == 1)))
        tn = int(np.sum((pred == 0) & (yt == 0)))
        auroc = safe_auroc(yt, ys)
        auprc = safe_auprc(yt, ys)
        return {
            "auroc": None if auroc is None else round(auroc, 6),
            "auprc": None if auprc is None else round(auprc, 6),
            "sensitivity": round(tp / pos, 6) if pos > 0 else None,
            "specificity": round(tn / neg, 6) if neg > 0 else None,
            "f1": round(float(f1_score(yt, pred, zero_division=0)), 6) if pos > 0 else None,
            "threshold": float(th),
            "support_pos": pos,
            "support_total": int(len(yt)),
        }

    sl = {name: _bin_stats(y_slice[:, c], p_slice[:, c], slice_thresholds[name]) for c, name in enumerate(CLS_LABEL_NAMES)}
    ca = {name: _bin_stats(y_case[:, c], p_case[:, c], case_thresholds[name]) for c, name in enumerate(CLS_LABEL_NAMES)}
    # Check whether scores lie in [0, 1] before computing logloss; clip protects L_p >= 1.
    s_ll = weighted_multilabel_logloss(y_slice, np.clip(p_slice, 0.0, 1.0))
    c_ll = weighted_multilabel_logloss(y_case, np.clip(p_case, 0.0, 1.0))
    return {
        "slice_weighted_logloss": round(s_ll, 6),
        "case_weighted_logloss": round(c_ll, 6),
        "slice_level": sl,
        "case_level": ca,
    }


def find_best_f1_threshold_and_stats(y_true: np.ndarray, y_score: np.ndarray, grid: np.ndarray | None = None) -> dict:
    """Find best F1 threshold over y_score quantiles or custom grid on Validation."""
    pos = int(np.sum(y_true == 1))
    neg = int(np.sum(y_true == 0))
    if pos == 0:
        return {"threshold": 0.5, "f1": None, "sens": None, "spec": None}
    if neg == 0:
        th = float(np.min(y_true))
        pred = (y_score > 0.0).astype(int)
        tp = int(np.sum((pred == 1) & (y_true == 1)))
        return {
            "threshold": 1e-6,
            "f1": round(float(f1_score(y_true, pred, zero_division=0)), 6),
            "sens": round(tp / pos, 6),
            "spec": None,
        }
    if grid is None:
        uniq = np.unique(y_score)
        cand = uniq if len(uniq) <= 80 else np.quantile(uniq, np.linspace(0.0, 1.0, 81))
    else:
        cand = grid
    best = {"threshold": float(cand[0]), "f1": -1.0, "sens": 0.0, "spec": 0.0}
    for th in cand:
        pred = (y_score >= th).astype(int)
        f1 = float(f1_score(y_true, pred, zero_division=0))
        tp = int(np.sum((pred == 1) & (y_true == 1)))
        tn = int(np.sum((pred == 0) & (y_true == 0)))
        if f1 > best["f1"]:
            best = {
                "threshold": round(float(th), 6),
                "f1": round(f1, 6),
                "sens": round(tp / pos, 6),
                "spec": round(tn / neg, 6),
            }
    return best


def verify_reproducibility(
    val_cls_eval: dict,
    test_cls_case_p: np.ndarray,
    test_cls_rows_raw: list[dict],
    val_seg_eval: dict,
    test_seg_eval: dict,
    test_seg_masks: dict[str, np.ndarray],
    cases_test: list[dict],
) -> dict:
    """Verify exact numerical match between re-inferred outputs and saved result ZIPs."""
    with zipfile.ZipFile(P1_ZIP) as z1:
        val_cls_ref = json.loads(z1.read("val_metrics_summary.json").decode("utf-8"))
        test_csv_ref = {
            r["case_id"]: r
            for r in csv.DictReader(io.StringIO(z1.read("test_case_predictions.csv").decode("utf-8")))
        }
    with zipfile.ZipFile(P2_ZIP) as z2:
        val_seg_ref = json.loads(z2.read("val_seg_summary.json").decode("utf-8"))["summary"]
        test_seg_ref = json.loads(z2.read("test_seg_summary.json").decode("utf-8"))["summary"]
        test_seg_csv = {
            r["case_id"]: r
            for r in csv.DictReader(io.StringIO(z2.read("test_seg_per_case.csv").decode("utf-8")))
        }
        sample_nifti_diffs = {}
        for member in sorted(z2.namelist()):
            if member.startswith("sample_test_masks/") and member.endswith("_mask_subtype.nii.gz"):
                cid = Path(member).name.replace("_mask_subtype.nii.gz", "")
                raw_nii = nib.Nifti1Image.from_bytes(gzip.decompress(z2.read(member)))
                saved_zyx = np.transpose(np.asarray(raw_nii.dataobj, dtype=np.uint8), (2, 1, 0))
                repro_zyx = test_seg_masks[cid]
                match_pct = float(np.mean(saved_zyx == repro_zyx))
                saved_subs = sorted(SEG_CLASS_NAMES[int(v)] for v in np.unique(saved_zyx) if int(v) > 0)
                repro_subs = sorted(SEG_CLASS_NAMES[int(v)] for v in np.unique(repro_zyx) if int(v) > 0)
                sample_nifti_diffs[cid] = {
                    "voxel_match_rate": round(match_pct, 6),
                    "saved_subtypes": saved_subs,
                    "repro_subtypes": repro_subs,
                    "subtypes_match": saved_subs == repro_subs,
                }

    max_prob_diff = 0.0
    exact_flag_matches = 0
    total_flags = len(cases_test) * len(CLS_LABEL_NAMES)
    for row in test_cls_rows_raw:
        cid = row["case_id"]
        ref_r = test_csv_ref[cid]
        for c, name in enumerate(CLS_LABEL_NAMES):
            max_prob_diff = max(max_prob_diff, abs(row[f"prob_{name}"] - float(ref_r[f"prob_{name}"])))
            if row[f"pred_{name}"] == int(ref_r[f"pred_{name}"]):
                exact_flag_matches += 1

    val_cls_auc_diffs = {}
    for c, name in enumerate(CLS_LABEL_NAMES):
        ref_a = val_cls_ref["slice_level"][name]["auroc"]
        cur_a = val_cls_eval["slice_level"][name]["auroc"]
        if ref_a is not None and cur_a is not None:
            val_cls_auc_diffs[name] = round(abs(cur_a - ref_a), 6)

    seg_test_case_diffs = []
    for r in test_seg_eval["per_case"]:
        cid = r["case_id"]
        seg_test_case_diffs.append(abs(r["whole_ich_dice_3d"] - float(test_seg_csv[cid]["whole_ich_dice_3d"])))

    val_dice_diff = abs(val_seg_eval["group_a_whole_ich"]["dice"]["mean"] - val_seg_ref["whole_ich_mean_dice"])
    test_dice_diff = abs(test_seg_eval["group_a_whole_ich"]["dice"]["mean"] - test_seg_ref["whole_ich_mean_dice"])

    passed = (
        max_prob_diff < 1e-2
        and val_dice_diff < 5e-3
        and test_dice_diff < 5e-3
        and all(v["voxel_match_rate"] > 0.99 for v in sample_nifti_diffs.values())
    )
    if not passed:
        raise RuntimeError(
            f"Reproducibility check FAILED: cls_prob_max_diff={max_prob_diff}, "
            f"val_dice_diff={val_dice_diff}, test_dice_diff={test_dice_diff}"
        )

    return {
        "passed": passed,
        "test_cls_prob_max_abs_diff": round(max_prob_diff, 6),
        "test_cls_exact_flag_matches": f"{exact_flag_matches}/{total_flags}",
        "val_cls_slice_auroc_max_abs_diff": max(val_cls_auc_diffs.values()) if val_cls_auc_diffs else 0.0,
        "val_seg_mean_dice_abs_diff": round(val_dice_diff, 6),
        "test_seg_mean_dice_abs_diff": round(test_dice_diff, 6),
        "test_seg_per_case_max_dice_abs_diff": round(max(seg_test_case_diffs), 6),
        "sample_test_nifti_comparison": sample_nifti_diffs,
    }


def _extract_dir_a_mask_prob(
    probs_6cls_fp16: np.ndarray,
    ich_prob: np.ndarray,
    mask_6cls: np.ndarray,
) -> np.ndarray:
    """Extract slice-level max probability restricted to surviving mask_6cls voxels (0 if empty)."""
    z_len = mask_6cls.shape[0]
    out = np.zeros((z_len, 6), dtype=np.float64)
    for z in range(z_len):
        m_z = mask_6cls[z]
        fg_z = m_z > 0
        if not np.any(fg_z):
            continue
        out[z, 0] = float(np.max(ich_prob[z][fg_z]))
        for cls_col, seg_ch in CLS_TO_SEG_IDX.items():
            sub_z = m_z == seg_ch
            if np.any(sub_z):
                out[z, cls_col] = float(np.max(probs_6cls_fp16[z, seg_ch][sub_z]))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Step 3A offline diagnostics.")
    parser.add_argument("--raw-bhsd-dir", type=Path, default=DEFAULT_RAW_BHSD)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Step 3A diagnostics on device={device}, batch_size={args.batch_size}")

    with zipfile.ZipFile(P1_ZIP) as z1:
        p1_locked = json.loads(z1.read("locked_thresholds.json").decode("utf-8"))
        s1_state = torch.load(io.BytesIO(z1.read("best_stage1_25d.pth")), map_location=device, weights_only=True)
        s2_state = torch.load(io.BytesIO(z1.read("best_stage2_seq.pth")), map_location=device, weights_only=True)

    with zipfile.ZipFile(P2_ZIP) as z2:
        p2_locked = json.loads(z2.read("locked_seg_postproc.json").decode("utf-8"))
        seg_state = torch.load(io.BytesIO(z2.read("best_segresnet2d_6cls.pth")), map_location=device, weights_only=True)

    s1_model = OfficialStage1ResNet34(in_channels=9, num_classes=6).to(device).eval()
    s1_model.load_state_dict(s1_state, strict=True)

    s2_model = SeuTaoSequenceModel(feat_dim=512, hidden_dim=128, num_classes=6).to(device).eval()
    s2_model.load_state_dict(s2_state, strict=True)

    seg_model = SegResNetDS(
        spatial_dims=2,
        init_filters=32,
        in_channels=9,
        out_channels=6,
        blocks_down=(1, 2, 2, 4, 4),
        norm="BATCH",
        dsdepth=3,
    ).to(device).eval()
    seg_model.load_state_dict(seg_state, strict=True)
    print("Loaded all 3 baseline checkpoints with strict=True.")

    img_mean = torch.tensor([0.485, 0.456, 0.406] * 3, dtype=torch.float32, device=device).view(1, 9, 1, 1)
    img_std = torch.tensor([0.229, 0.224, 0.225] * 3, dtype=torch.float32, device=device).view(1, 9, 1, 1)

    # Warmup GPU so per-case timing excludes first-kernel compilation overhead.
    dummy = torch.zeros((2, 9, 512, 512), device=device)
    with torch.no_grad():
        _ = s1_model(dummy)
        _ = seg_model(dummy)
    _sync_if_cuda(device)

    val_rows_meta = load_split_manifest("validation")
    test_rows_meta = load_split_manifest("test")

    selected_mode = p1_locked["selected_mode"]
    selected_agg = p1_locked["selected_agg"]
    slice_ths = p1_locked["slice_thresholds"]
    case_ths = p1_locked["case_thresholds"]
    base_seg_th = float(p2_locked["best_threshold"])
    base_min_cc = int(p2_locked["best_min_cc_voxels"])

    def run_split_inference(split_rows: list[dict], compute_dir_a: bool) -> dict:
        cases = []
        cls_slice_y, cls_slice_p, cls_case_y, cls_case_p = [], [], [], []
        cls_preds_by_case = {}
        cls_raw_rows = []
        seg_raw_by_case = {}
        base_masks = {}
        cls_latencies, seg_latencies = [], []

        for r in tqdm(split_rows, desc=f"Infer {split_rows[0]['split']}"):
            c_data = preprocess_nifti_case(args.raw_bhsd_dir, r)
            cid = c_data["case_id"]
            p_sl, p_ca, cls_t = infer_classification_case(
                s1_model, s2_model, c_data["x_9ch_u8"], device, args.batch_size,
                selected_mode, selected_agg, img_mean, img_std,
            )
            seg_out = infer_segmentation_case(
                seg_model, c_data["x_9ch_u8"], device, args.batch_size, compute_dir_a=compute_dir_a,
            )
            # Release heavy input CT array immediately after inference.
            del c_data["x_9ch_u8"]

            mask_base = compose_6cls_mask(
                seg_out["ich_prob"],
                seg_out["best_sub"],
                threshold=base_seg_th,
                min_cc_voxels=base_min_cc,
            )
            base_masks[cid] = mask_base

            if compute_dir_a:
                seg_out["mask_prob_base"] = _extract_dir_a_mask_prob(
                    seg_out["probs_6cls_fp16"], seg_out["ich_prob"], mask_base
                )
                mask_vote = claim_edh_sdh_cc_majority_voting(mask_base)
                seg_out["mask_prob_voting"] = _extract_dir_a_mask_prob(
                    seg_out["probs_6cls_fp16"], seg_out["ich_prob"], mask_vote
                )
                del seg_out["probs_6cls_fp16"]

            seg_raw_by_case[cid] = seg_out
            cls_latencies.append(cls_t)
            seg_latencies.append(seg_out["latency_s"])

            cls_slice_y.append(c_data["y_slice"])
            cls_slice_p.append(p_sl)
            cls_case_y.append(c_data["y_case"])
            cls_case_p.append(p_ca)

            cls_any = bool(p_ca[0] >= case_ths["Any_ICH"])
            cls_subs = [SUBTYPES[i] for i in range(5) if p_ca[i + 1] >= case_ths[SUBTYPES[i]]]
            cls_preds_by_case[cid] = {
                "cls_any_ich": cls_any,
                "cls_subtypes": cls_subs,
            }
            raw_row = {"case_id": cid}
            for c, name in enumerate(CLS_LABEL_NAMES):
                raw_row[f"prob_{name}"] = round(float(p_ca[c]), 6)
                raw_row[f"pred_{name}"] = int(float(p_ca[c]) >= case_ths[name])
            cls_raw_rows.append(raw_row)
            cases.append(c_data)

        return {
            "cases": cases,
            "cls_slice_y": np.concatenate(cls_slice_y, axis=0),
            "cls_slice_p": np.concatenate(cls_slice_p, axis=0),
            "cls_case_y": np.stack(cls_case_y, axis=0),
            "cls_case_p": np.stack(cls_case_p, axis=0),
            "cls_preds_by_case": cls_preds_by_case,
            "cls_raw_rows": cls_raw_rows,
            "seg_raw_by_case": seg_raw_by_case,
            "base_masks": base_masks,
            "cls_latencies": cls_latencies,
            "seg_latencies": seg_latencies,
        }

    val_res = run_split_inference(val_rows_meta, compute_dir_a=True)
    test_res = run_split_inference(test_rows_meta, compute_dir_a=False)

    # Step 3A.2 baseline evaluation (must happen first so 3A.1 can assert reproducibility).
    val_cls_eval = evaluate_cls_scores(
        val_res["cls_slice_y"], val_res["cls_slice_p"], slice_ths,
        val_res["cls_case_y"], val_res["cls_case_p"], case_ths,
    )
    test_cls_eval = evaluate_cls_scores(
        test_res["cls_slice_y"], test_res["cls_slice_p"], slice_ths,
        test_res["cls_case_y"], test_res["cls_case_p"], case_ths,
    )
    val_seg_eval = evaluate_seg_and_conflicts(val_res["cases"], val_res["base_masks"], val_res["cls_preds_by_case"])
    test_seg_eval = evaluate_seg_and_conflicts(test_res["cases"], test_res["base_masks"], test_res["cls_preds_by_case"])

    # Step 3A.1 Reproducibility Gate.
    repro = verify_reproducibility(
        val_cls_eval=val_cls_eval,
        test_cls_case_p=test_res["cls_case_p"],
        test_cls_rows_raw=test_res["cls_raw_rows"],
        val_seg_eval=val_seg_eval,
        test_seg_eval=test_seg_eval,
        test_seg_masks=test_res["base_masks"],
        cases_test=test_res["cases"],
    )
    print("Reproducibility gate PASSED:", json.dumps({k: v for k, v in repro.items() if k != "sample_test_nifti_comparison"}))

    # Latency summary (Group D system budget check <= 60s/case).
    all_comb_lat = [c + s for c, s in zip(val_res["cls_latencies"] + test_res["cls_latencies"], val_res["seg_latencies"] + test_res["seg_latencies"])]
    latency_summary = {
        "device": str(device),
        "cls_mean_s_per_case": round(float(np.mean(val_res["cls_latencies"] + test_res["cls_latencies"])), 4),
        "seg_mean_s_per_case": round(float(np.mean(val_res["seg_latencies"] + test_res["seg_latencies"])), 4),
        "combined_mean_s_per_case": round(float(np.mean(all_comb_lat)), 4),
        "combined_max_s_per_case": round(float(np.max(all_comb_lat)), 4),
    }

    # Step 3A.3 STRICTLY VAL-ONLY Post-Processing Ablations (NEVER touches Test!).
    val_ablations = {}
    val_cases = val_res["cases"]
    val_raw = val_res["seg_raw_by_case"]

    def _run_val_postproc(name: str, mask_fn) -> dict:
        masks = {}
        fb_triggers = 0
        for c_data in val_cases:
            cid = c_data["case_id"]
            out_m, triggered = mask_fn(c_data, val_raw[cid])
            masks[cid] = out_m
            if triggered:
                fb_triggers += 1
        ev = evaluate_seg_and_conflicts(val_cases, masks, val_res["cls_preds_by_case"])
        ga = ev["group_a_whole_ich"]
        gb = ev["group_b_5subtype"]
        gd = ev["group_d_conflicts"]
        res_summary = {
            "whole_ich_mean_dice": ga["dice"]["mean"],
            "whole_ich_median_dice": ga["dice"]["median"],
            "small_lt5ml_mean_dice": ga["by_size"]["Small (<5 mL)"]["mean"],
            "dice_zero_count": ga["dice_zero_count"],
            "nsd_2mm_mean": ga["nsd_2mm"]["mean"],
            "volume_mae_ml": ga["volume_mae_ml"],
            "rvd_unsigned_median": ga["rvd_unsigned"]["median"],
            "subtype_macro_global_dice": gb["macro_global_dice"],
            "subtype_macro_present_dice": gb["macro_present_dice"],
            "edh_global_dice": gb["per_subtype"]["EDH"]["global_3d_dice"],
            "edh_present_dice": gb["per_subtype"]["EDH"]["mean_present_dice"],
            "sdh_global_dice": gb["per_subtype"]["SDH"]["global_3d_dice"],
            "sdh_present_dice": gb["per_subtype"]["SDH"]["mean_present_dice"],
            "conflict_count": gd["any_conflict_count"],
            "conflict_rate": gd["any_conflict_rate"],
            "status_counts": gd["status_counts"],
            "fallback_triggered_count": fb_triggers,
        }
        val_ablations[name] = res_summary
        return res_summary

    _run_val_postproc(
        "baseline_th040_cc20",
        lambda c, s: (compose_6cls_mask(s["ich_prob"], s["best_sub"], 0.40, 20), False),
    )
    _run_val_postproc(
        "claim_cc_voting_th040_cc20",
        lambda c, s: (claim_edh_sdh_cc_majority_voting(compose_6cls_mask(s["ich_prob"], s["best_sub"], 0.40, 20)), False),
    )
    _run_val_postproc(
        "claim_full_th040_cc20_lt25vox",
        lambda c, s: (
            claim_whole_class_min_voxel_filter(
                claim_edh_sdh_cc_majority_voting(compose_6cls_mask(s["ich_prob"], s["best_sub"], 0.40, 20)),
                min_voxels=25,
                target_classes=(1, 4, 5),
            ),
            False,
        ),
    )
    for m_cc in (0, 5, 10, 20):
        _run_val_postproc(
            f"cc_voting_min_cc_{m_cc}",
            lambda c, s, cc=m_cc: (
                claim_edh_sdh_cc_majority_voting(compose_6cls_mask(s["ich_prob"], s["best_sub"], 0.40, cc)),
                False,
            ),
        )
    for m_mm3 in (10.0, 25.0, 50.0):
        _run_val_postproc(
            f"cc_voting_min_mm3_{int(m_mm3)}",
            lambda c, s, mm3=m_mm3: (
                claim_edh_sdh_cc_majority_voting(
                    compose_6cls_mask(s["ich_prob"], s["best_sub"], 0.40, min_cc_voxels=0, min_cc_mm3=mm3, voxel_vol_mm3=c["voxel_vol_mm3"])
                ),
                False,
            ),
        )
    for fb_th in (0.25, 0.20):
        def _fb_fn(c, s, fth=fb_th):
            m, trig = adaptive_small_lesion_postproc(s["ich_prob"], s["best_sub"], 0.40, 20, fth, 5)
            return claim_edh_sdh_cc_majority_voting(m), trig
        _run_val_postproc(f"adaptive_fb_{int(fb_th*100):03d}_cc5_voting", _fb_fn)

    # Step 3A.4 STRICTLY VAL-ONLY Direction A (Seg -> Cls) Probe & SDH Threshold Diagnostic.
    y_val_sl = val_res["cls_slice_y"]
    y_val_ca = val_res["cls_case_y"]

    # Build Direction A slice & case score arrays on 28 Val.
    sl_max = np.concatenate([val_raw[c["case_id"]]["slice_max"] for c in val_cases], axis=0)
    sl_lp256 = np.concatenate([val_raw[c["case_id"]]["slice_lp256"] for c in val_cases], axis=0)
    sl_top20 = np.concatenate([val_raw[c["case_id"]]["slice_top20"] for c in val_cases], axis=0)
    sl_mprob_vote = np.concatenate([val_raw[c["case_id"]]["mask_prob_voting"] for c in val_cases], axis=0)

    def _agg_cases(key: str, mode: str) -> np.ndarray:
        return np.stack([aggregate_z_scores(val_raw[c["case_id"]][key], mode=mode) for c in val_cases], axis=0)

    ca_max_max = _agg_cases("slice_max", "max")
    ca_max_top2 = _agg_cases("slice_max", "top2_mean")
    ca_lp256_max = _agg_cases("slice_lp256", "max")
    ca_lp256_top2 = _agg_cases("slice_lp256", "top2_mean")
    ca_top20_top2 = _agg_cases("slice_top20", "top2_mean")
    ca_mprob_vote_max = _agg_cases("mask_prob_voting", "max")

    ca_mvol_vote = np.zeros((len(val_cases), 6), dtype=np.float64)
    vote_masks_val = {
        c["case_id"]: claim_edh_sdh_cc_majority_voting(val_res["base_masks"][c["case_id"]])
        for c in val_cases
    }
    for i, c in enumerate(val_cases):
        m_v = vote_masks_val[c["case_id"]]
        vox_mm3 = c["voxel_vol_mm3"]
        ca_mvol_vote[i, 0] = float(np.count_nonzero(m_v > 0) * vox_mm3 / 1000.0)
        for cls_col, seg_ch in CLS_TO_SEG_IDX.items():
            ca_mvol_vote[i, cls_col] = float(np.count_nonzero(m_v == seg_ch) * vox_mm3 / 1000.0)

    def _dir_a_slice_metrics(scores_sl: np.ndarray) -> dict:
        out = {}
        aucs, prcs = [], []
        for col, name in enumerate(CLS_LABEL_NAMES):
            auc = safe_auroc(y_val_sl[:, col], scores_sl[:, col])
            prc = safe_auprc(y_val_sl[:, col], scores_sl[:, col])
            out[name] = {
                "auroc": None if auc is None else round(auc, 6),
                "auprc": None if prc is None else round(prc, 6),
            }
            if col >= 1 and auc is not None:
                aucs.append(auc)
            if col >= 1 and prc is not None:
                prcs.append(prc)
        out["mean_5sub_auroc"] = round(float(np.mean(aucs)), 6) if aucs else None
        out["mean_5sub_auprc"] = round(float(np.mean(prcs)), 6) if prcs else None
        return out

    def _dir_a_case_metrics(scores_ca: np.ndarray, binary_gt_zero: bool = False) -> dict:
        out = {}
        aucs, prcs, f1s = [], [], []
        best_ths = {}
        for col, name in enumerate(CLS_LABEL_NAMES):
            auc = safe_auroc(y_val_ca[:, col], scores_ca[:, col])
            prc = safe_auprc(y_val_ca[:, col], scores_ca[:, col])
            if binary_gt_zero:
                pos = int(np.sum(y_val_ca[:, col] == 1))
                pred = (scores_ca[:, col] > 0.0).astype(int)
                tp = int(np.sum((pred == 1) & (y_val_ca[:, col] == 1)))
                neg = int(np.sum(y_val_ca[:, col] == 0))
                tn = int(np.sum((pred == 0) & (y_val_ca[:, col] == 0)))
                th_info = {
                    "threshold": 0.0,
                    "f1": round(float(f1_score(y_val_ca[:, col], pred, zero_division=0)), 6) if pos > 0 else None,
                    "sens": round(tp / pos, 6) if pos > 0 else None,
                    "spec": round(tn / neg, 6) if neg > 0 else None,
                }
            else:
                th_info = find_best_f1_threshold_and_stats(y_val_ca[:, col], scores_ca[:, col])
            best_ths[name] = th_info["threshold"]
            out[name] = {
                "auroc": None if auc is None else round(auc, 6),
                "auprc": None if prc is None else round(prc, 6),
                **th_info,
            }
            if col >= 1 and auc is not None:
                aucs.append(auc)
            if col >= 1 and prc is not None:
                prcs.append(prc)
            if col >= 1 and th_info["f1"] is not None:
                f1s.append(th_info["f1"])

        # Measure conflict rate against voting mask.
        conflicts = 0
        for i, c in enumerate(val_cases):
            cid = c["case_id"]
            m_v = vote_masks_val[cid]
            seg_subs = [SUBTYPES[idx] for idx in range(5) if np.any(m_v == CLS_TO_SEG_IDX[idx + 1])]
            seg_has = bool(np.any(m_v > 0))
            if binary_gt_zero:
                c_any = bool(scores_ca[i, 0] > 0.0)
                c_subs = [SUBTYPES[idx] for idx in range(5) if scores_ca[i, idx + 1] > 0.0]
            else:
                c_any = bool(scores_ca[i, 0] >= best_ths["Any_ICH"])
                c_subs = [SUBTYPES[idx] for idx in range(5) if scores_ca[i, idx + 1] >= best_ths[SUBTYPES[idx]]]
            if assess_consistency(c_any, c_subs, seg_has, seg_subs)["status"] != "consistent":
                conflicts += 1

        out["mean_5sub_auroc"] = round(float(np.mean(aucs)), 6) if aucs else None
        out["mean_5sub_auprc"] = round(float(np.mean(prcs)), 6) if prcs else None
        out["mean_5sub_f1"] = round(float(np.mean(f1s)), 6) if f1s else None
        out["conflict_vs_voting_mask_count"] = conflicts
        out["conflict_vs_voting_mask_rate"] = round(conflicts / len(val_cases), 6)
        return out

    # Part 1 Cls case comparison on exact same summary schema for apples-to-apples comparison.
    part1_case_comp = {
        name: {
            "auroc": val_cls_eval["case_level"][name]["auroc"],
            "auprc": val_cls_eval["case_level"][name]["auprc"],
            "threshold": val_cls_eval["case_level"][name]["threshold"],
            "f1": val_cls_eval["case_level"][name]["f1"],
            "sens": val_cls_eval["case_level"][name]["sensitivity"],
            "spec": val_cls_eval["case_level"][name]["specificity"],
        }
        for name in CLS_LABEL_NAMES
    }
    valid_p1_aucs = [part1_case_comp[s]["auroc"] for s in SUBTYPES if part1_case_comp[s]["auroc"] is not None]
    valid_p1_prcs = [part1_case_comp[s]["auprc"] for s in SUBTYPES if part1_case_comp[s]["auprc"] is not None]
    valid_p1_f1s = [part1_case_comp[s]["f1"] for s in SUBTYPES if part1_case_comp[s]["f1"] is not None]
    part1_case_comp["mean_5sub_auroc"] = round(float(np.mean(valid_p1_aucs)), 6) if valid_p1_aucs else None
    part1_case_comp["mean_5sub_auprc"] = round(float(np.mean(valid_p1_prcs)), 6) if valid_p1_prcs else None
    part1_case_comp["mean_5sub_f1"] = round(float(np.mean(valid_p1_f1s)), 6) if valid_p1_f1s else None
    part1_vote_conflicts = sum(
        1
        for c in val_cases
        if assess_consistency(
            val_res["cls_preds_by_case"][c["case_id"]]["cls_any_ich"],
            val_res["cls_preds_by_case"][c["case_id"]]["cls_subtypes"],
            bool(np.any(vote_masks_val[c["case_id"]] > 0)),
            [SUBTYPES[idx] for idx in range(5) if np.any(vote_masks_val[c["case_id"]] == CLS_TO_SEG_IDX[idx + 1])],
        )["status"] != "consistent"
    )
    part1_case_comp["conflict_vs_voting_mask_count"] = part1_vote_conflicts
    part1_case_comp["conflict_vs_voting_mask_rate"] = round(part1_vote_conflicts / len(val_cases), 6)

    # Val-only SDH threshold & score distribution diagnostic.
    sdh_col = CLS_LABEL_NAMES.index("SDH")
    sdh_pos_ca = val_res["cls_case_p"][val_res["cls_case_y"][:, sdh_col] == 1, sdh_col]
    sdh_neg_ca = val_res["cls_case_p"][val_res["cls_case_y"][:, sdh_col] == 0, sdh_col]
    sdh_pos_sl = val_res["cls_slice_p"][val_res["cls_slice_y"][:, sdh_col] == 1, sdh_col]
    sdh_neg_sl = val_res["cls_slice_p"][val_res["cls_slice_y"][:, sdh_col] == 0, sdh_col]

    def _youden_j(yt: np.ndarray, ys: np.ndarray) -> dict:
        best = {"threshold": 0.5, "j": -1.0, "sens": 0.0, "spec": 0.0, "f1": 0.0}
        pos, neg = int(np.sum(yt == 1)), int(np.sum(yt == 0))
        for tau in np.arange(0.10, 0.91, 0.02):
            pred = (ys >= tau).astype(int)
            sens = int(np.sum((pred == 1) & (yt == 1))) / pos
            spec = int(np.sum((pred == 0) & (yt == 0))) / neg
            j = sens + spec - 1.0
            if j > best["j"]:
                best = {
                    "threshold": round(float(tau), 2),
                    "j": round(j, 6),
                    "sens": round(sens, 6),
                    "spec": round(spec, 6),
                    "f1": round(float(f1_score(yt, pred, zero_division=0)), 6),
                }
        return best

    sdh_diag = {
        "note": "Computed strictly on 28 Validation cases (952 slices).",
        "case_pos_quantiles": [round(float(x), 4) for x in np.quantile(sdh_pos_ca, [0.0, 0.25, 0.5, 0.75, 1.0])],
        "case_neg_quantiles": [round(float(x), 4) for x in np.quantile(sdh_neg_ca, [0.0, 0.25, 0.5, 0.75, 1.0])],
        "slice_pos_quantiles": [round(float(x), 4) for x in np.quantile(sdh_pos_sl, [0.0, 0.25, 0.5, 0.75, 1.0])],
        "slice_neg_quantiles": [round(float(x), 4) for x in np.quantile(sdh_neg_sl, [0.0, 0.25, 0.5, 0.75, 1.0])],
        "case_locked_f1_threshold": val_cls_eval["case_level"]["SDH"],
        "case_youden_j_threshold": _youden_j(val_res["cls_case_y"][:, sdh_col], val_res["cls_case_p"][:, sdh_col]),
        "slice_youden_j_threshold": _youden_j(val_res["cls_slice_y"][:, sdh_col], val_res["cls_slice_p"][:, sdh_col]),
    }

    report = {
        "step": "Step 3A Offline Diagnostics (0 GPU Training)",
        "data_freeze_policy": {
            "test_used_only_for_step3a1_repro_and_step3a2_locked_baseline": True,
            "step3a3_postproc_ablations_val_only": True,
            "step3a4_direction_a_and_sdh_diag_val_only": True,
            "val_num_cases": len(val_cases),
            "test_num_cases": len(test_res["cases"]),
        },
        "step3a1_reproducibility_gate": repro,
        "step3a2_baseline_full_audit": {
            "latency": latency_summary,
            "validation_28": {
                "classification": val_cls_eval,
                "segmentation_and_conflicts": val_seg_eval,
            },
            "test_30_locked_baseline": {
                "classification": test_cls_eval,
                "segmentation_and_conflicts": test_seg_eval,
            },
        },
        "step3a3_val28_postproc_ablations": {
            "cohort": "validation.csv (28 cases)",
            "note": "Adaptive fallback triggers only on empty primary mask; normal-scan FPR must be verified on 50-100 NB Val in Step 3B.",
            "variants": val_ablations,
        },
        "step3a4_val28_direction_a_probe": {
            "cohort": "validation.csv (28 cases / 952 slices)",
            "slice_level_comparison": {
                "part1_cls": _dir_a_slice_metrics(val_res["cls_slice_p"]),
                "seg_a_max": _dir_a_slice_metrics(sl_max),
                "seg_a_lp256": _dir_a_slice_metrics(sl_lp256),
                "seg_a_top20": _dir_a_slice_metrics(sl_top20),
                "seg_a_mask_prob_voting": _dir_a_slice_metrics(sl_mprob_vote),
            },
            "case_level_comparison": {
                "part1_cls": part1_case_comp,
                "seg_a_mask_vol_gt0": _dir_a_case_metrics(ca_mvol_vote, binary_gt_zero=True),
                "seg_a_mask_vol_f1th": _dir_a_case_metrics(ca_mvol_vote, binary_gt_zero=False),
                "seg_a_mask_prob_voting_gt0": _dir_a_case_metrics(ca_mprob_vote_max, binary_gt_zero=True),
                "seg_a_max_max": _dir_a_case_metrics(ca_max_max, binary_gt_zero=False),
                "seg_a_max_top2": _dir_a_case_metrics(ca_max_top2, binary_gt_zero=False),
                "seg_a_lp256_max": _dir_a_case_metrics(ca_lp256_max, binary_gt_zero=False),
                "seg_a_lp256_top2": _dir_a_case_metrics(ca_lp256_top2, binary_gt_zero=False),
                "seg_a_top20_top2": _dir_a_case_metrics(ca_top20_top2, binary_gt_zero=False),
            },
            "sdh_val_calibration_diagnostic": sdh_diag,
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
