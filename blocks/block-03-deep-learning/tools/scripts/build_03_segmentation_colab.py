#!/usr/bin/env python3
"""Generate Notebook 03: Modular 6-Class (0..5) Segmentation Experiments from Shared BHSD Bundle."""

from __future__ import annotations

import json
from pathlib import Path

BLOCK3_DIR = Path(__file__).resolve().parents[2]
OUT_NB_PATH = BLOCK3_DIR / "notebooks" / "03_Block3_Segmentation.ipynb"


def build_notebook() -> dict:
    notebook: dict = {
        "cells": [],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 2,
    }

    def add_md(text: str) -> None:
        lines = [line + "\n" for line in text.strip().split("\n")]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        notebook["cells"].append(
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": lines,
            }
        )

    def add_code(text: str) -> None:
        lines = [line + "\n" for line in text.strip().split("\n")]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        notebook["cells"].append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": lines,
            }
        )

    # Cell 1: Overview
    add_md(
        """# 03 - BLOCK 3: THUC NGHIEM PHAN DOAN DA LOP 0..5 (2D & 2.5D MODULAR SEGMENTATION)

Notebook nay **chi lam nhiem vu huan luyen va thu nghiem Phan doan 6 lop (`0..5`: 5 mau + Whole-ICH)** cho cac mang **`spatial_dims=2`** (hoc theo lat cat 2D hoac 2.5D) tu goi du lieu `bhsd_processed_512.tar` da tao o **Notebook 01** (khong can tai lai BHSD hay tien xu ly lai).

> Neu ban muon chay thu nghiem cac mang **3D khoi that (`spatial_dims=3`)** nhu `SegResNet 3D`, `SegResNetDS 3D` hay `SwinUNETR 3D`, hay mo notebook **`03b_Block3_Segmentation_3D.ipynb`** (dung chung goi `bhsd_processed_512.tar`).

**Cac tuy chon de thu nghiem nhanh nhieu phuong phap khac nhau:**
- Doi **`EXPERIMENT_NAME`** cho tung lan chay de luu tach biet checkpoint, log, hinh 5 mau va file zip.
- Doi **`SLICE_MODE`**:
  - `"2.5d"`: ghep 3 lat lien tiep `(z-1, z, z+1)` x 3 cua so CT = **`9 kenh`** (Mac dinh, theo chuan 2.5D cua NVIDIA NVAUTO).
  - `"2d"`: chi lay 1 lat trung tam `z` x 3 cua so CT = **`3 kenh`** (de so sanh ablation `2D` vs `2.5D`).
- Doi **`ARCH`** (tat ca chay tren `spatial_dims=2` voi `in_channels = 9` hoac `3` theo `SLICE_MODE`):
  - `"segresnetds"`: **NVIDIA NVAUTO SegResNetDS** (`dsdepth=3`, kien truc Hang 1 Dice INSTANCE 2022)
  - `"unet"`: **MONAI Residual UNet** (ablation baseline)
  - `"attention_unet"`: **MONAI Attention U-Net** (Oktay et al. 2018, Attention Gates loc nen/xuong so; ablation baseline)
  - `"swinunetr"`: **MONAI SwinUNETR (ban 2D/2.5D)** *(ablation baseline; neu chay tren GPU T4 nho, giam `BATCH_SIZE = 8`)*
- Doi **`LOSS_TYPE`**: `"dice_ce"` (`DiceCELoss`) hoac `"dice_focal"` (`DiceFocalLoss`, tap trung lop hiem `EDH`/`SAH`).
- Tuy chinh **`NEG_RATIO`** va **`EDH_REPEAT`** de thu can bang du lieu khac nhau.

> **Huong dan nhanh neu chay tren Kaggle:** Chon `Accelerator = GPU T4 x2` (tranh P100), bat `Internet = On`, bam **Add Input** gan Output cua Notebook 01 (chua `bhsd_processed_512.tar`) roi bam **Run All**."""
    )

    # Cell 2: Experiment Config & Setup
    add_md(
        """## Buoc 1: Cau hinh thu nghiem (Chinh sua thong so tai day truoc khi bam Run all)"""
    )
    add_code(
        """!pip install -q monai nibabel scikit-learn tqdm matplotlib scipy

import csv
import gc
import json
import math
import os
import random
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.losses import DeepSupervisionLoss, DiceCELoss, DiceFocalLoss
from monai.networks.nets import AttentionUnet, SegResNetDS, SwinUNETR, UNet
from scipy.ndimage import binary_erosion, distance_transform_edt, label, zoom
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

# ==================== BANG CAU HINH THU NGHIEM ====================
EXPERIMENT_NAME = "seg_segresnetds_25d_6cls"
SLICE_MODE = "2.5d"       # Tuy chon: "2.5d" (3 lat = 9 kenh) hoac "2d" (1 lat = 3 kenh)
ARCH = "segresnetds"      # Tuy chon: "segresnetds", "unet", "attention_unet", "swinunetr"
LOSS_TYPE = "dice_ce"     # Tuy chon: "dice_ce", "dice_focal"

NUM_EPOCHS = 80
BATCH_SIZE = 16           # Giam xuong 8 neu chay "swinunetr" tren T4
LR = 2e-4
NEG_RATIO = 0.45
EDH_REPEAT = 2
SEED = 2026
USE_GOOGLE_DRIVE = True
CUSTOM_BUNDLE_TAR = ""    # De trong de tu dong tim; hoac dien duong dan cu the toi bhsd_processed_512.tar
# ==================================================================

IS_KAGGLE = Path("/kaggle/working").exists()

def pack_zip(zip_path: Path, item_paths: list[str | Path]) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in item_paths:
            p = Path(item)
            if not p.exists():
                continue
            if p.is_dir():
                for child in sorted(p.rglob("*")):
                    if child.is_file():
                        zf.write(child, arcname=str(Path(p.name) / child.relative_to(p)))
            else:
                zf.write(p, arcname=p.name)

assert SLICE_MODE in ("2d", "2.5d"), f"SLICE_MODE khong hop le: {SLICE_MODE}"
IN_CHANNELS = 9 if SLICE_MODE == "2.5d" else 3

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

assert torch.cuda.is_available(), "Hay bat GPU (tren Kaggle chon GPU T4 x2; tren Colab chon T4 / L4 / A100)!"
device = torch.device("cuda")
gpu_name = torch.cuda.get_device_name(0)
if IS_KAGGLE and "P100" in gpu_name.upper():
    print("CANH BAO: Ban dang chon GPU P100 (doi cu, de loi PyTorch AMP). Khuyen nghi doi sang 'GPU T4 x2' trong Session options!")
print(
    f"Moi truong: {'Kaggle' if IS_KAGGLE else 'Colab/Local'} | GPU: {gpu_name} | Exp: {EXPERIMENT_NAME} | "
    f"Arch: {ARCH} ({SLICE_MODE}, {IN_CHANNELS}ch) | Loss: {LOSS_TYPE}"
)
"""
    )

    # Cell 3: Unpack Shared Bundle
    add_md(
        """## Buoc 2: Nap nhanh goi du lieu dung chung `bhsd_processed_512.tar`

Tu dong tim `bhsd_processed_512.tar` trong Google Drive (Colab) hoac `/kaggle/working` + `/kaggle/input/**` (Kaggle), doc truc tiep `manifest.json`, `_x.npy` va `_m.npy` (`0..5`)."""
    )
    add_code(
        """if IS_KAGGLE:
    CACHE_ROOT = Path("/kaggle/tmp/bhsd_cache")
    RUN_DIR = Path(f"/kaggle/tmp/runs/{EXPERIMENT_NAME}")
    DRIVE_RESULTS_DIR = Path("/kaggle/working/results_segmentation")

    bundle_candidates: list[Path] = []
    if CUSTOM_BUNDLE_TAR.strip():
        bundle_candidates.append(Path(CUSTOM_BUNDLE_TAR.strip()))
    bundle_candidates.append(Path("/kaggle/working/bhsd_processed_512.tar"))
    if Path("/kaggle/input").exists():
        bundle_candidates.extend(sorted(Path("/kaggle/input").rglob("bhsd_processed_512.tar")))

    BUNDLE_TAR = next((p for p in bundle_candidates if p.exists()), None)
    if BUNDLE_TAR is None and Path("/kaggle/input").exists():
        unpacked_manifest = next(
            (m for m in sorted(Path("/kaggle/input").rglob("manifest.json")) if (m.parent / "npy").is_dir()),
            None,
        )
        if unpacked_manifest is not None:
            CACHE_ROOT = unpacked_manifest.parent
            print("Tim thay du lieu da xa san trong /kaggle/input:", CACHE_ROOT)
else:
    CACHE_ROOT = Path("/content/bhsd_cache")
    RUN_DIR = Path(f"/content/runs/{EXPERIMENT_NAME}")
    DRIVE_DATA_DIR = Path("/content/Block3_BHSD_Processed")
    if USE_GOOGLE_DRIVE:
        try:
            from google.colab import drive

            drive.mount("/content/drive")
            DRIVE_DATA_DIR = Path("/content/drive/MyDrive/Block3_BHSD_Processed")
        except Exception as exc:
            print(f"Khong the mount Google Drive ({exc}), tim trong /content/Block3_BHSD_Processed.")
    BUNDLE_TAR = Path(CUSTOM_BUNDLE_TAR.strip()) if CUSTOM_BUNDLE_TAR.strip() else (DRIVE_DATA_DIR / "bhsd_processed_512.tar")
    DRIVE_RESULTS_DIR = DRIVE_DATA_DIR / "results_segmentation"

NPY_DIR = CACHE_ROOT / "npy"
MANIFEST_PATH = CACHE_ROOT / "manifest.json"
DRIVE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RUN_DIR.mkdir(parents=True, exist_ok=True)
os.chdir(RUN_DIR)

if not MANIFEST_PATH.exists():
    if BUNDLE_TAR is not None and BUNDLE_TAR.exists():
        CACHE_ROOT.mkdir(parents=True, exist_ok=True)
        print(f"Dang xa {BUNDLE_TAR} -> {CACHE_ROOT} ...")
        t0 = time.time()
        subprocess.run(["tar", "-xf", str(BUNDLE_TAR), "-C", str(CACHE_ROOT)], check=True)
        print(f"Xa xong sau {time.time() - t0:.1f}s!")
    else:
        hint = (
            "Tren Kaggle: hay bam Add Input -> chon Output cua Notebook 01 (co bhsd_processed_512.tar) roi Run all lai!"
            if IS_KAGGLE
            else f"Khong tim thay {BUNDLE_TAR}. Hay chay Notebook 01 (01_Block3_Data_Preprocessing.ipynb) truoc!"
        )
        raise FileNotFoundError(hint)
else:
    print("Da co san cache tai:", CACHE_ROOT)

manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
valid_cases = manifest["valid_cases"]
case_meta = manifest["case_meta"]
CLASS_NAMES = {1: "EDH", 2: "IPH", 3: "IVH", 4: "SAH", 5: "SDH"}

train_set = set(valid_cases["train"])
val_set = set(valid_cases["validation"])
test_set = set(valid_cases["test"])
assert train_set.isdisjoint(val_set) and train_set.isdisjoint(test_set) and val_set.isdisjoint(test_set)

for sp in ("train", "validation", "test"):
    for cid in valid_cases[sp]:
        assert (NPY_DIR / f"{cid}_x.npy").exists() and (NPY_DIR / f"{cid}_m.npy").exists(), f"Thieu file .npy cua {cid}"

total_pos_train = sum(len(case_meta[c]["pos_slices"]) for c in valid_cases["train"])
print(
    f"Da nap manifest 6-lop: Train={len(valid_cases['train'])} ({total_pos_train} lat duong) | "
    f"Val={len(valid_cases['validation'])} | Test={len(valid_cases['test'])}"
)
"""
    )

    # Cell 4: Balanced Sampler + mmap Dataset + Multi-Class GPU Aug
    add_md(
        """## Buoc 3: Lay mau can bang lop hiem & Tang cuong 6 lop tren GPU (`mmap_mode="r"`, `num_workers=0`)

Dung `NEG_RATIO` va `EDH_REPEAT` tu bang cau hinh. Mask `0..5` luon augment bang `mode="nearest"` de giu nguyen chinh xac nhan so nguyen."""
    )
    add_code(
        """ALL_TRAIN_POS_ITEMS = [
    (cid, z, case_meta[cid]["z_len"])
    for cid in valid_cases["train"]
    for z in case_meta[cid]["pos_slices"]
]
ALL_TRAIN_EDH_ITEMS = [
    (cid, z, case_meta[cid]["z_len"])
    for cid in valid_cases["train"]
    for z in case_meta[cid]["slices_by_class"]["1"]
]
ALL_TRAIN_NEG_ITEMS = [
    (cid, z, case_meta[cid]["z_len"])
    for cid in valid_cases["train"]
    for z in case_meta[cid]["brain_neg_slices"]
]


def sample_balanced_epoch_items(neg_ratio: float = NEG_RATIO, edh_repeat: int = EDH_REPEAT):
    num_pos = len(ALL_TRAIN_POS_ITEMS)
    num_neg = min(len(ALL_TRAIN_NEG_ITEMS), max(1, int(num_pos * neg_ratio)))
    sampled_neg = random.sample(ALL_TRAIN_NEG_ITEMS, num_neg) if ALL_TRAIN_NEG_ITEMS else []
    combined = list(ALL_TRAIN_POS_ITEMS) + list(ALL_TRAIN_EDH_ITEMS) * edh_repeat + sampled_neg
    random.shuffle(combined)
    return combined


class SegSliceDataset(Dataset):
    def __init__(self, npy_dir: Path, case_ids: list[str], items: list[tuple[str, int, int]], slice_mode: str = SLICE_MODE):
        self.items = items
        self.slice_mode = slice_mode
        self._x_mmaps: dict[str, np.ndarray] = {}
        self._m_mmaps: dict[str, np.ndarray] = {}
        for cid in case_ids:
            self._x_mmaps[cid] = np.load(npy_dir / f"{cid}_x.npy", mmap_mode="r")
            self._m_mmaps[cid] = np.load(npy_dir / f"{cid}_m.npy", mmap_mode="r")

    def set_epoch_items(self, items: list[tuple[str, int, int]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        cid, z, z_len = self.items[idx]
        x_vol = self._x_mmaps[cid]
        m_vol = self._m_mmaps[cid]
        if self.slice_mode == "2.5d":
            z_prev = max(0, z - 1)
            z_next = min(z_len - 1, z + 1)
            x_u8 = np.concatenate([x_vol[z_prev], x_vol[z], x_vol[z_next]], axis=0)
        else:
            x_u8 = x_vol[z].copy()
        mask_u8 = m_vol[z].copy()[None, :, :]
        return torch.from_numpy(x_u8), torch.from_numpy(mask_u8)


def gpu_seg_augment_and_normalize(
    x_uint8_gpu: torch.Tensor,
    m_uint8_gpu: torch.Tensor | None = None,
    augment: bool = False,
):
    x = x_uint8_gpu.float().div_(255.0)
    m = m_uint8_gpu.float() if m_uint8_gpu is not None else None

    if augment:
        b_size = x.shape[0]
        is_25d = x.shape[1] == 9
        z_perm = torch.tensor([6, 7, 8, 3, 4, 5, 0, 1, 2], device=x.device) if is_25d else None
        theta = torch.zeros((b_size, 2, 3), dtype=torch.float32, device=x.device)

        for b in range(b_size):
            if is_25d and random.random() < 0.5:
                x[b] = x[b, z_perm]
            if random.random() < 0.5:
                x[b] = torch.flip(x[b], dims=[-1])
                if m is not None:
                    m[b] = torch.flip(m[b], dims=[-1])

            if random.random() < 0.7:
                ang = math.radians(random.uniform(-15.0, 15.0))
                inv_s = 1.0 / random.uniform(0.85, 1.15)
                tx = random.uniform(-0.10, 0.10)
                ty = random.uniform(-0.10, 0.10)
            else:
                ang, inv_s, tx, ty = 0.0, 1.0, 0.0, 0.0

            cos_a = math.cos(ang) * inv_s
            sin_a = math.sin(ang) * inv_s
            theta[b, 0, 0], theta[b, 0, 1], theta[b, 0, 2] = cos_a, -sin_a, tx
            theta[b, 1, 0], theta[b, 1, 1], theta[b, 1, 2] = sin_a, cos_a, ty

        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        if m is not None:
            m = F.grid_sample(m, grid, mode="nearest", padding_mode="zeros", align_corners=False)

        if random.random() < 0.5:
            x = x * random.uniform(0.85, 1.15)
        if random.random() < 0.5:
            x = x + random.uniform(-0.05, 0.05)
        if random.random() < 0.2:
            x = x + torch.randn_like(x) * 0.03
        x = x.clamp_(0.0, 1.0)

    x = (x - 0.5) / 0.5
    if m is not None:
        return x, m.round().clamp_(0, 5)
    return x


init_items = sample_balanced_epoch_items(neg_ratio=NEG_RATIO, edh_repeat=EDH_REPEAT)
train_seg_ds = SegSliceDataset(NPY_DIR, valid_cases["train"], init_items, slice_mode=SLICE_MODE)
train_seg_loader = DataLoader(train_seg_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
print(
    f"San sang DataLoader 6-lop ({SLICE_MODE}, {IN_CHANNELS}ch): {len(ALL_TRAIN_POS_ITEMS)} lat duong + "
    f"{len(ALL_TRAIN_EDH_ITEMS) * EDH_REPEAT} EDH bo sung + lat lanh = {len(init_items)} mau/epoch"
)
"""
    )

    # Cell 5: Configurable Architecture + Loss + Training Loop
    add_md(
        """## Buoc 4: Huan luyen mang phan doan 6 lop (`SLICE_MODE`, `ARCH` & `LOSS_TYPE`)

Chon dong bo `SLICE_MODE` (`2.5d` hoac `2d`), `ARCH` (`segresnetds`, `unet`, `attention_unet`, `swinunetr`) va `LOSS_TYPE` (`dice_ce`, `dice_focal`). Luu trong so tot nhat vao `best_{EXPERIMENT_NAME}.pth`."""
    )
    add_code(
        """def compute_3d_dice(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    p = pred_bin > 0
    g = gt_bin > 0
    p_sum = int(np.count_nonzero(p))
    g_sum = int(np.count_nonzero(g))
    if p_sum == 0 and g_sum == 0:
        return 1.0
    inter = int(np.count_nonzero(p & g))
    return float(2.0 * inter / (p_sum + g_sum))


def build_case_slices_uint8(x_vol_uint8: np.ndarray, slice_mode: str = SLICE_MODE) -> torch.Tensor:
    if slice_mode == "2d":
        return torch.from_numpy(np.array(x_vol_uint8, copy=True))
    z_len = x_vol_uint8.shape[0]
    slices_9ch = []
    for z in range(z_len):
        z_prev = max(0, z - 1)
        z_next = min(z_len - 1, z + 1)
        slices_9ch.append(np.concatenate([x_vol_uint8[z_prev], x_vol_uint8[z], x_vol_uint8[z_next]], axis=0))
    return torch.from_numpy(np.stack(slices_9ch, axis=0))


def predict_case_ich_and_subtype(model: nn.Module, cid: str, use_tta: bool = False):
    x_vol = np.load(NPY_DIR / f"{cid}_x.npy", mmap_mode="r")
    x_slices_u8 = build_case_slices_uint8(x_vol, slice_mode=SLICE_MODE)
    ich_list, sub_list = [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, x_slices_u8.shape[0], BATCH_SIZE):
            batch_u8 = x_slices_u8[start : start + BATCH_SIZE].to(device, non_blocking=True)
            batch_x = gpu_seg_augment_and_normalize(batch_u8, m_uint8_gpu=None, augment=False)
            with torch.amp.autocast("cuda"):
                logits = model(batch_x)
                if isinstance(logits, (list, tuple)):
                    logits = logits[0]
            probs = torch.softmax(logits.float(), dim=1)
            if use_tta:
                with torch.amp.autocast("cuda"):
                    logits_f = model(torch.flip(batch_x, dims=[-1]))
                    if isinstance(logits_f, (list, tuple)):
                        logits_f = logits_f[0]
                probs_f = torch.flip(torch.softmax(logits_f.float(), dim=1), dims=[-1])
                probs = 0.5 * (probs + probs_f)
            ich_list.append((1.0 - probs[:, 0]).half().cpu().numpy())
            sub_list.append((1 + torch.argmax(probs[:, 1:], dim=1)).to(torch.uint8).cpu().numpy())
    return np.concatenate(ich_list, axis=0), np.concatenate(sub_list, axis=0)


def postprocess_fg_3d_cc(fg_bin: np.ndarray, min_cc_voxels: int) -> np.ndarray:
    bin_vol = (fg_bin > 0).astype(np.uint8)
    if min_cc_voxels <= 0 or int(np.sum(bin_vol)) == 0:
        return bin_vol
    labeled, num_feat = label(bin_vol, structure=np.ones((3, 3, 3), dtype=np.uint8))
    if num_feat > 0:
        counts = np.bincount(labeled.ravel())
        remove_mask = counts < min_cc_voxels
        remove_mask[0] = False
        bin_vol[remove_mask[labeled]] = 0
    return bin_vol


def compose_6cls_mask(ich_prob: np.ndarray, best_sub: np.ndarray, threshold: float = 0.5, min_cc_voxels: int = 0) -> np.ndarray:
    fg = postprocess_fg_3d_cc(ich_prob >= threshold, min_cc_voxels=min_cc_voxels)
    return np.where(fg > 0, best_sub, 0).astype(np.uint8)


def evaluate_multiclass_global_dice(pred_vols: list[np.ndarray], gt_vols: list[np.ndarray]):
    whole_dices = [compute_3d_dice(p > 0, g > 0) for p, g in zip(pred_vols, gt_vols)]
    global_sub_dice = {}
    for c in range(1, 6):
        inter = sum(int(np.count_nonzero((p == c) & (g == c))) for p, g in zip(pred_vols, gt_vols))
        p_sum = sum(int(np.count_nonzero(p == c)) for p in pred_vols)
        g_sum = sum(int(np.count_nonzero(g == c)) for g in gt_vols)
        global_sub_dice[CLASS_NAMES[c]] = (2.0 * inter / (p_sum + g_sum)) if (p_sum + g_sum) > 0 else 0.0
    return float(np.mean(whole_dices)), float(np.mean(list(global_sub_dice.values()))), global_sub_dice


def build_seg_model(arch_name: str, in_channels: int = IN_CHANNELS) -> nn.Module:
    if arch_name == "segresnetds":
        return SegResNetDS(
            spatial_dims=2,
            init_filters=32,
            in_channels=in_channels,
            out_channels=6,
            blocks_down=(1, 2, 2, 4, 4),
            norm="BATCH",
            dsdepth=3,
        )
    if arch_name == "unet":
        return UNet(
            spatial_dims=2,
            in_channels=in_channels,
            out_channels=6,
            channels=(32, 64, 128, 256, 512),
            strides=(2, 2, 2, 2),
            num_res_units=2,
        )
    if arch_name == "attention_unet":
        return AttentionUnet(
            spatial_dims=2,
            in_channels=in_channels,
            out_channels=6,
            channels=(32, 64, 128, 256, 512),
            strides=(2, 2, 2, 2),
        )
    if arch_name == "swinunetr":
        return SwinUNETR(
            in_channels=in_channels,
            out_channels=6,
            feature_size=24,
            spatial_dims=2,
        )
    raise ValueError(f"Unsupported ARCH: {arch_name}")


def build_seg_loss(loss_type: str, use_ds: bool) -> nn.Module:
    if loss_type == "dice_ce":
        base = DiceCELoss(
            include_background=False,
            squared_pred=True,
            smooth_nr=0.0,
            smooth_dr=1e-5,
            softmax=True,
            to_onehot_y=True,
            batch=True,
        )
    elif loss_type == "dice_focal":
        base = DiceFocalLoss(
            include_background=False,
            squared_pred=True,
            softmax=True,
            to_onehot_y=True,
            batch=True,
            gamma=2.0,
        )
    else:
        raise ValueError(f"Unsupported LOSS_TYPE: {loss_type}")
    return DeepSupervisionLoss(loss=base, weight_mode="exp") if use_ds else base


seg_model = build_seg_model(ARCH, in_channels=IN_CHANNELS).to(device)
criterion_seg = build_seg_loss(LOSS_TYPE, use_ds=(ARCH == "segresnetds"))

WARMUP_EPOCHS = 3
optimizer_seg = torch.optim.AdamW(seg_model.parameters(), lr=LR, weight_decay=1e-5)


def lr_lambda(ep_idx: int) -> float:
    if ep_idx < WARMUP_EPOCHS:
        return 0.1 + 0.9 * (ep_idx / float(WARMUP_EPOCHS))
    progress = (ep_idx - WARMUP_EPOCHS) / float(max(1, NUM_EPOCHS - WARMUP_EPOCHS))
    return 0.005 + 0.995 * 0.5 * (1.0 + math.cos(math.pi * progress))


scheduler_seg = torch.optim.lr_scheduler.LambdaLR(optimizer_seg, lr_lambda=lr_lambda)
scaler_seg = torch.amp.GradScaler("cuda")

val_cids = valid_cases["validation"]
val_gt_masks = [np.load(NPY_DIR / f"{cid}_m.npy") for cid in val_cids]

CKPT_PATH = f"best_{EXPERIMENT_NAME}.pth"
train_loss_history = []
val_dice_history = []
best_combined_val = -1.0

print(f"Bat dau huan luyen [{EXPERIMENT_NAME}] ({ARCH} - {SLICE_MODE}, {IN_CHANNELS}ch + {LOSS_TYPE}) trong {NUM_EPOCHS} epochs...")
for epoch in range(1, NUM_EPOCHS + 1):
    train_seg_ds.set_epoch_items(sample_balanced_epoch_items(neg_ratio=NEG_RATIO, edh_repeat=EDH_REPEAT))
    seg_model.train()
    loss_sum = 0.0

    for x_u8, m_u8 in tqdm(train_seg_loader, desc=f"Seg Ep {epoch}/{NUM_EPOCHS}", leave=False):
        x_b, m_b = gpu_seg_augment_and_normalize(
            x_u8.to(device, non_blocking=True), m_u8.to(device, non_blocking=True), augment=True
        )
        optimizer_seg.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            outputs = seg_model(x_b)
        outputs_fp32 = [o.float() for o in outputs] if isinstance(outputs, (list, tuple)) else outputs.float()
        loss = criterion_seg(outputs_fp32, m_b)
        scaler_seg.scale(loss).backward()
        scaler_seg.unscale_(optimizer_seg)
        torch.nn.utils.clip_grad_norm_(seg_model.parameters(), 1.0)
        scaler_seg.step(optimizer_seg)
        scaler_seg.update()
        loss_sum += float(loss.item()) * x_b.size(0)

    scheduler_seg.step()
    avg_loss = loss_sum / len(train_seg_ds)
    train_loss_history.append((epoch, avg_loss))

    if epoch % 2 == 0 or epoch == NUM_EPOCHS:
        pred_6cls_list = [
            compose_6cls_mask(*predict_case_ich_and_subtype(seg_model, cid, use_tta=False), threshold=0.5, min_cc_voxels=0)
            for cid in val_cids
        ]
        w_dice, sub_macro, sub_dict = evaluate_multiclass_global_dice(pred_6cls_list, val_gt_masks)
        comb_val = 0.5 * w_dice + 0.5 * sub_macro
        val_dice_history.append((epoch, w_dice, sub_macro, comb_val))

        sub_str = " | ".join(f"{k}:{v:.2f}" for k, v in sub_dict.items())
        print(
            f"Epoch {epoch:2d}/{NUM_EPOCHS} | Loss: {avg_loss:.4f} | "
            f"Val Whole={w_dice:.4f} | 5-Sub={sub_macro:.4f} [{sub_str}]"
        )
        if comb_val > best_combined_val:
            best_combined_val = comb_val
            torch.save(seg_model.state_dict(), CKPT_PATH)
            print(f"  -> Da luu {CKPT_PATH} (Combined = {best_combined_val:.4f})")

del val_gt_masks
gc.collect()
"""
    )

    # Cell 6: Validation-Only 2x TTA & 3D CC Calibration
    add_md(
        """## Buoc 5: Khoa hau xu ly 2x TTA + Loc nhieu 3D tren Validation (28 ca)"""
    )
    add_code(
        """seg_model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
seg_model.eval()

val_preds_raw = {cid: predict_case_ich_and_subtype(seg_model, cid, use_tta=True) for cid in tqdm(val_cids, desc="Val 2x TTA")}
val_gt_list = [np.load(NPY_DIR / f"{cid}_m.npy") for cid in val_cids]

raw_05_vols = [compose_6cls_mask(*val_preds_raw[cid], threshold=0.50, min_cc_voxels=0) for cid in val_cids]
val_raw_whole, val_raw_sub, _ = evaluate_multiclass_global_dice(raw_05_vols, val_gt_list)

BEST_TH, BEST_MIN_CC, BEST_COMB_SCORE, BEST_VAL_WHOLE, BEST_VAL_SUB = 0.50, 0, -1.0, 0.0, 0.0
for th in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]:
    for min_cc in [0, 10, 20, 35, 50]:
        cand_vols = [compose_6cls_mask(*val_preds_raw[cid], threshold=th, min_cc_voxels=min_cc) for cid in val_cids]
        w_d, s_d, _ = evaluate_multiclass_global_dice(cand_vols, val_gt_list)
        comb = 0.5 * w_d + 0.5 * s_d
        if comb > BEST_COMB_SCORE:
            BEST_COMB_SCORE, BEST_VAL_WHOLE, BEST_VAL_SUB = comb, w_d, s_d
            BEST_TH, BEST_MIN_CC = float(th), int(min_cc)

locked_postproc = {
    "experiment_name": EXPERIMENT_NAME,
    "arch": ARCH,
    "slice_mode": SLICE_MODE,
    "in_channels": IN_CHANNELS,
    "loss_type": LOSS_TYPE,
    "best_threshold": BEST_TH,
    "best_min_cc_voxels": BEST_MIN_CC,
    "val_tta_05_whole_ich_dice": val_raw_whole,
    "val_tta_05_sub_macro_dice": val_raw_sub,
    "val_locked_whole_ich_dice": BEST_VAL_WHOLE,
    "val_locked_sub_macro_dice": BEST_VAL_SUB,
}
Path("locked_seg_postproc.json").write_text(json.dumps(locked_postproc, indent=2), encoding="utf-8")
print(f"KHOA HAU XU LY: th={BEST_TH:.2f}, min_cc={BEST_MIN_CC} -> Val Whole={BEST_VAL_WHOLE:.4f} | 5-Sub={BEST_VAL_SUB:.4f}")

del val_preds_raw, val_gt_list
gc.collect()
"""
    )

    # Cell 7: Test Evaluation + 3D Slicer Exports
    add_md(
        """## Buoc 6: Cham diem 30 ca Test (Whole-ICH + 5 the 1..5) & Xuat NIfTI cho 3D Slicer

Su dung ngay `_m.npy` va ma tran `affine` luu trong `manifest.json` de tinh 3D Dice, HD95 (mm), Volume MAE (mL), va xuat 3 cap NIfTI mau (`mask_subtype.nii.gz`, `mask_ich.nii.gz`)."""
    )
    add_code(
        """def compute_hd95_mm(pred_zyx: np.ndarray, gt_zyx: np.ndarray, spacing_zyx_mm: tuple[float, float, float]):
    p, g = pred_zyx > 0, gt_zyx > 0
    if not np.any(p) and not np.any(g):
        return 0.0
    if bool(np.any(p)) != bool(np.any(g)):
        return None
    struct = np.ones((3, 3, 3), dtype=bool)
    p_b = p ^ binary_erosion(p, structure=struct, border_value=0)
    g_b = g ^ binary_erosion(g, structure=struct, border_value=0)
    if not np.any(p_b):
        p_b = p
    if not np.any(g_b):
        g_b = g
    dt_g = distance_transform_edt(~g_b, sampling=spacing_zyx_mm)
    dt_p = distance_transform_edt(~p_b, sampling=spacing_zyx_mm)
    return float(np.percentile(np.concatenate([dt_g[p_b], dt_p[g_b]]), 95))


def restore_6cls_to_hw(pred_512_zyx: np.ndarray, target_hw_zyx: tuple[int, int]) -> np.ndarray:
    if pred_512_zyx.shape[1:] == target_hw_zyx:
        return pred_512_zyx
    factors = (target_hw_zyx[0] / pred_512_zyx.shape[1], target_hw_zyx[1] / pred_512_zyx.shape[2])
    out = [zoom(pred_512_zyx[z], factors, order=0).astype(np.uint8) for z in range(pred_512_zyx.shape[0])]
    return np.clip(np.stack(out, axis=0), 0, 5).astype(np.uint8)


def size_bucket(vol_ml: float) -> str:
    if vol_ml < 5.0:
        return "Small (<5 mL)"
    if vol_ml <= 25.0:
        return "Medium (5-25 mL)"
    return "Large (>25 mL)"


def evaluate_split_6cls_3d(case_ids: list[str], model: nn.Module, threshold: float, min_cc_voxels: int):
    rows = []
    global_acc = {c: {"inter": 0, "p_sum": 0, "g_sum": 0} for c in range(1, 6)}

    for cid in tqdm(sorted(case_ids), desc="Cham diem 6-lop 3D"):
        gt_zyx = np.load(NPY_DIR / f"{cid}_m.npy")
        meta = case_meta[cid]
        sx, sy, sz = meta["spacing_xyz_mm"]
        voxel_vol_mm3 = meta["voxel_vol_mm3"]

        ich_p, best_s = predict_case_ich_and_subtype(model, cid, use_tta=True)
        pred_512 = compose_6cls_mask(ich_p, best_s, threshold=threshold, min_cc_voxels=min_cc_voxels)
        pred_zyx = restore_6cls_to_hw(pred_512, gt_zyx.shape[1:])

        whole_dice = compute_3d_dice(pred_zyx > 0, gt_zyx > 0)
        hd95_mm = compute_hd95_mm(pred_zyx > 0, gt_zyx > 0, (sz, sy, sx))
        gt_vol_ml = float(np.sum(gt_zyx > 0) * voxel_vol_mm3 / 1000.0)
        pred_vol_ml = float(np.sum(pred_zyx > 0) * voxel_vol_mm3 / 1000.0)

        per_sub_dice, per_sub_vol_gt, per_sub_vol_pred = {}, {}, {}
        for c in range(1, 6):
            st_name = CLASS_NAMES[c]
            p_c, g_c = pred_zyx == c, gt_zyx == c
            inter = int(np.count_nonzero(p_c & g_c))
            p_cnt, g_cnt = int(np.count_nonzero(p_c)), int(np.count_nonzero(g_c))
            global_acc[c]["inter"] += inter
            global_acc[c]["p_sum"] += p_cnt
            global_acc[c]["g_sum"] += g_cnt
            per_sub_vol_gt[st_name] = round(g_cnt * voxel_vol_mm3 / 1000.0, 3)
            per_sub_vol_pred[st_name] = round(p_cnt * voxel_vol_mm3 / 1000.0, 3)
            per_sub_dice[st_name] = round(2.0 * inter / (p_cnt + g_cnt), 6) if g_cnt > 0 else None

        rows.append(
            {
                "case_id": cid,
                "whole_ich_dice_3d": round(whole_dice, 6),
                "hd95_mm": None if hd95_mm is None else round(hd95_mm, 3),
                "gt_vol_ml": round(gt_vol_ml, 3),
                "pred_vol_ml": round(pred_vol_ml, 3),
                "abs_vol_err_ml": round(abs(pred_vol_ml - gt_vol_ml), 3),
                "size_bucket": size_bucket(gt_vol_ml),
                "subtypes": meta["subtypes"],
                "subtype_dice": per_sub_dice,
                "subtype_gt_ml": per_sub_vol_gt,
                "subtype_pred_ml": per_sub_vol_pred,
            }
        )
    return rows, global_acc


def summarize_6cls_rows(rows: list[dict], global_acc: dict) -> dict:
    dices = np.array([r["whole_ich_dice_3d"] for r in rows], dtype=np.float64)
    hd95s = [r["hd95_mm"] for r in rows if r["hd95_mm"] is not None]
    gt_vols = np.array([r["gt_vol_ml"] for r in rows], dtype=np.float64)
    pred_vols = np.array([r["pred_vol_ml"] for r in rows], dtype=np.float64)
    abs_errs = np.array([r["abs_vol_err_ml"] for r in rows], dtype=np.float64)
    pearson_r = float(np.corrcoef(gt_vols, pred_vols)[0, 1]) if np.std(gt_vols) > 1e-8 and np.std(pred_vols) > 1e-8 else None

    by_size = {}
    for bucket in ("Small (<5 mL)", "Medium (5-25 mL)", "Large (>25 mL)"):
        b_d = [r["whole_ich_dice_3d"] for r in rows if r["size_bucket"] == bucket]
        by_size[bucket] = {"count": len(b_d), "mean_dice": float(np.mean(b_d)) if b_d else None, "median_dice": float(np.median(b_d)) if b_d else None}

    per_subtype = {}
    for c in range(1, 6):
        st = CLASS_NAMES[c]
        acc = global_acc[c]
        g_d = (2.0 * acc["inter"] / (acc["p_sum"] + acc["g_sum"])) if (acc["p_sum"] + acc["g_sum"]) > 0 else None
        p_d = [r["subtype_dice"][st] for r in rows if r["subtype_dice"][st] is not None]
        v_e = [abs(r["subtype_pred_ml"][st] - r["subtype_gt_ml"][st]) for r in rows if r["subtype_dice"][st] is not None]
        per_subtype[st] = {
            "present_cases": len(p_d),
            "global_3d_dice": None if g_d is None else float(g_d),
            "mean_present_dice": float(np.mean(p_d)) if p_d else None,
            "median_present_dice": float(np.median(p_d)) if p_d else None,
            "vol_mae_present_ml": float(np.mean(v_e)) if v_e else None,
        }

    valid_gd = [v["global_3d_dice"] for v in per_subtype.values() if v["global_3d_dice"] is not None]
    valid_pd = [v["mean_present_dice"] for v in per_subtype.values() if v["mean_present_dice"] is not None]
    return {
        "num_cases": len(rows),
        "whole_ich_mean_dice": float(np.mean(dices)),
        "whole_ich_median_dice": float(np.median(dices)),
        "whole_ich_std_dice": float(np.std(dices)),
        "whole_ich_q25_dice": float(np.percentile(dices, 25)),
        "whole_ich_q75_dice": float(np.percentile(dices, 75)),
        "mean_hd95_mm": float(np.mean(hd95s)) if hd95s else None,
        "median_hd95_mm": float(np.median(hd95s)) if hd95s else None,
        "hd95_valid_cases": len(hd95s),
        "volume_mae_ml": float(np.mean(abs_errs)),
        "volume_pearson_r": pearson_r,
        "subtype_macro_global_dice": float(np.mean(valid_gd)) if valid_gd else None,
        "subtype_macro_present_dice": float(np.mean(valid_pd)) if valid_pd else None,
        "by_size": by_size,
        "per_subtype": per_subtype,
    }


val_rows, val_gacc = evaluate_split_6cls_3d(valid_cases["validation"], seg_model, BEST_TH, BEST_MIN_CC)
test_rows, test_gacc = evaluate_split_6cls_3d(valid_cases["test"], seg_model, BEST_TH, BEST_MIN_CC)

val_seg_summary = {"experiment_name": EXPERIMENT_NAME, "arch": ARCH, "slice_mode": SLICE_MODE, "in_channels": IN_CHANNELS, "threshold": BEST_TH, "min_cc_voxels": BEST_MIN_CC, "summary": summarize_6cls_rows(val_rows, val_gacc), "train_loss_history": train_loss_history, "val_dice_history": val_dice_history}
test_seg_summary = {"experiment_name": EXPERIMENT_NAME, "arch": ARCH, "slice_mode": SLICE_MODE, "in_channels": IN_CHANNELS, "threshold": BEST_TH, "min_cc_voxels": BEST_MIN_CC, "summary": summarize_6cls_rows(test_rows, test_gacc)}
Path("val_seg_summary.json").write_text(json.dumps(val_seg_summary, indent=2), encoding="utf-8")
Path("test_seg_summary.json").write_text(json.dumps(test_seg_summary, indent=2), encoding="utf-8")

csv_fields = ["case_id", "gt_vol_ml", "pred_vol_ml", "abs_vol_err_ml", "whole_ich_dice_3d", "hd95_mm", "size_bucket", "subtypes", "dice_EDH", "dice_IPH", "dice_IVH", "dice_SAH", "dice_SDH"]
with open("test_seg_per_case.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=csv_fields)
    w.writeheader()
    for r in test_rows:
        w.writerow({**{k: r[k] for k in ("case_id", "gt_vol_ml", "pred_vol_ml", "abs_vol_err_ml", "whole_ich_dice_3d", "hd95_mm", "size_bucket")}, "subtypes": ", ".join(r["subtypes"]), **{f"dice_{st}": r["subtype_dice"][st] for st in ("EDH", "IPH", "IVH", "SAH", "SDH")}})

SAMPLE_DIR = Path("sample_test_masks")
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
sorted_test = sorted(test_rows, key=lambda x: x["whole_ich_dice_3d"], reverse=True)
sample_picks = [sorted_test[0]["case_id"], sorted_test[len(sorted_test) // 2]["case_id"]]
multi_sub = [r["case_id"] for r in sorted_test if len(r["subtypes"]) >= 2 and r["case_id"] not in sample_picks]
sample_picks.append(multi_sub[0] if multi_sub else sorted_test[-1]["case_id"])

for cid in sample_picks:
    meta = case_meta[cid]
    affine_4x4 = np.array(meta["affine"], dtype=np.float64)
    target_hw = (meta["orig_shape_xyz"][1], meta["orig_shape_xyz"][0])
    ich_p, best_s = predict_case_ich_and_subtype(seg_model, cid, use_tta=True)
    pred_512 = compose_6cls_mask(ich_p, best_s, threshold=BEST_TH, min_cc_voxels=BEST_MIN_CC)
    pred_orig_zyx = restore_6cls_to_hw(pred_512, target_hw)
    pred_sub_xyz = np.transpose(pred_orig_zyx, (2, 1, 0)).astype(np.uint8)
    pred_ich_xyz = (pred_sub_xyz > 0).astype(np.uint8)

    nii_sub = nib.Nifti1Image(pred_sub_xyz, affine_4x4)
    nii_sub.set_zooms(tuple(meta["spacing_xyz_mm"]))
    nib.save(nii_sub, str(SAMPLE_DIR / f"{cid}_mask_subtype.nii.gz"))

    nii_ich = nib.Nifti1Image(pred_ich_xyz, affine_4x4)
    nii_ich.set_zooms(tuple(meta["spacing_xyz_mm"]))
    nib.save(nii_ich, str(SAMPLE_DIR / f"{cid}_mask_ich.nii.gz"))

ts = test_seg_summary["summary"]
print("=" * 92)
print(f"[{EXPERIMENT_NAME}] TEST WHOLE-ICH (n=30): Mean={ts['whole_ich_mean_dice']:.4f} | Median={ts['whole_ich_median_dice']:.4f} | MAE={ts['volume_mae_ml']:.2f} mL | r={ts['volume_pearson_r']:.4f}")
for c in range(1, 6):
    st = CLASS_NAMES[c]
    inf = ts["per_subtype"][st]
    print(f"  {c}: {st:<4s} ({inf['present_cases']:2d} ca) -> Global 3D Dice={inf['global_3d_dice']:.4f} | Mean Present={inf['mean_present_dice']:.4f} | MAE={inf['vol_mae_present_ml']:.2f} mL")
print(f"5-Subtype Macro Global Dice = {ts['subtype_macro_global_dice']:.4f}")
print("=" * 92)
"""
    )

    # Cell 8: Plots + Package Results
    add_md(
        """## Buoc 7: Ve bieu do 5 mau & Dong goi ket qua luu len Google Drive"""
    )
    add_code(
        """fig, axes = plt.subplots(1, 3, figsize=(17, 5))
if val_dice_history:
    eps = [x[0] for x in val_dice_history]
    axes[0].plot(eps, [x[1] for x in val_dice_history], marker="o", label="Val Whole-ICH 3D Dice")
    axes[0].plot(eps, [x[2] for x in val_dice_history], marker="s", linestyle="--", label="Val 5-Subtype Macro Dice")
axes[0].set_title(f"[{EXPERIMENT_NAME}] Validation 3D Dice")
axes[0].set_xlabel("Epoch")
axes[0].set_ylim(0.0, 1.0)
axes[0].legend()
axes[0].grid(alpha=0.3)

test_dices = [r["whole_ich_dice_3d"] for r in test_rows]
axes[1].hist(test_dices, bins=10, range=(0, 1), color="steelblue", edgecolor="black", alpha=0.8)
axes[1].axvline(ts["whole_ich_mean_dice"], color="red", linewidth=2, label=f"Mean={ts['whole_ich_mean_dice']:.3f}")
axes[1].axvline(ts["whole_ich_median_dice"], color="orange", linestyle="--", linewidth=2, label=f"Median={ts['whole_ich_median_dice']:.3f}")
axes[1].set_title(f"Whole-ICH 3D Dice ({len(test_rows)} Test)")
axes[1].legend()
axes[1].grid(alpha=0.3)

gt_v = [r["gt_vol_ml"] for r in test_rows]
pr_v = [r["pred_vol_ml"] for r in test_rows]
max_v = max(max(gt_v), max(pr_v), 1.0) * 1.05
axes[2].scatter(gt_v, pr_v, color="darkorange", alpha=0.85, edgecolors="black")
axes[2].plot([0, max_v], [0, max_v], "k--", alpha=0.6)
axes[2].set_title(f"GT vs AI Volume (MAE={ts['volume_mae_ml']:.2f} mL, r={ts['volume_pearson_r']:.3f})")
axes[2].set_xlim(0, max_v)
axes[2].set_ylim(0, max_v)
axes[2].grid(alpha=0.3)
plt.tight_layout()
plt.savefig("test_dice_distribution.png", dpi=200, bbox_inches="tight")
plt.show()

COLOR_MAP = {
    1: np.array([1.0, 0.90, 0.0]),
    2: np.array([1.0, 0.15, 0.15]),
    3: np.array([0.0, 0.90, 1.0]),
    4: np.array([0.15, 0.95, 0.15]),
    5: np.array([0.95, 0.20, 0.95]),
}


def overlay_5colors(gray_2d: np.ndarray, label_2d: np.ndarray, alpha: float = 0.65) -> np.ndarray:
    rgb = np.stack([gray_2d, gray_2d, gray_2d], axis=-1).astype(np.float32)
    for cls_id, col in COLOR_MAP.items():
        msk = label_2d == cls_id
        if np.any(msk):
            rgb[msk] = (1.0 - alpha) * rgb[msk] + alpha * col
    return np.clip(rgb, 0.0, 1.0)


n_t = len(sorted_test)
pick_indices = [i for i in [0, 1, n_t // 2 - 1, n_t // 2, n_t - 2, n_t - 1] if 0 <= i < n_t]
pick_indices = list(dict.fromkeys(pick_indices))

fig, axes = plt.subplots(len(pick_indices), 3, figsize=(14, 4.2 * len(pick_indices)))
if len(pick_indices) == 1:
    axes = np.expand_dims(axes, axis=0)

for row_i, idx in enumerate(pick_indices):
    r = sorted_test[idx]
    cid = r["case_id"]
    x_vol = np.load(NPY_DIR / f"{cid}_x.npy", mmap_mode="r")
    m_gt = np.load(NPY_DIR / f"{cid}_m.npy")
    ich_p, best_s = predict_case_ich_and_subtype(seg_model, cid, use_tta=True)
    m_pred = compose_6cls_mask(ich_p, best_s, threshold=BEST_TH, min_cc_voxels=BEST_MIN_CC)
    best_z = int(np.argmax(np.sum((m_gt > 0) | (m_pred > 0), axis=(1, 2))))
    gray = x_vol[best_z, 0].astype(np.float32) / 255.0

    axes[row_i, 0].imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
    axes[row_i, 0].set_title(f"{cid[:16]}... (z={best_z})\\nCT Brain", fontsize=9)
    axes[row_i, 0].axis("off")
    axes[row_i, 1].imshow(overlay_5colors(gray, m_gt[best_z]))
    axes[row_i, 1].set_title(f"GT 5 mau ({r['gt_vol_ml']:.1f} mL)\\n{', '.join(r['subtypes'])}", fontsize=9)
    axes[row_i, 1].axis("off")
    axes[row_i, 2].imshow(overlay_5colors(gray, m_pred[best_z]))
    axes[row_i, 2].set_title(f"AI 5 mau ({r['pred_vol_ml']:.1f} mL)\\nWhole Dice: {r['whole_ich_dice_3d']:.3f}", fontsize=9)
    axes[row_i, 2].axis("off")

legend_patches = [Patch(facecolor=COLOR_MAP[c], label=f"{c}: {CLASS_NAMES[c]}") for c in range(1, 6)]
fig.legend(handles=legend_patches, loc="upper center", ncol=5, fontsize=9.5, frameon=True, bbox_to_anchor=(0.5, 1.01))
plt.tight_layout(rect=[0, 0, 1, 0.98])
plt.savefig("test_seg_visualizations.png", dpi=200, bbox_inches="tight")
plt.show()

OUTPUT_ZIP = f"results_{EXPERIMENT_NAME}.zip"
pack_zip(
    Path(OUTPUT_ZIP),
    [
        CKPT_PATH,
        "locked_seg_postproc.json",
        "val_seg_summary.json",
        "test_seg_summary.json",
        "test_seg_per_case.csv",
        "test_dice_distribution.png",
        "test_seg_visualizations.png",
        "sample_test_masks",
    ],
)
drive_zip = DRIVE_RESULTS_DIR / OUTPUT_ZIP
if Path(OUTPUT_ZIP).resolve() != drive_zip.resolve():
    shutil.copy2(OUTPUT_ZIP, drive_zip)

preview_dir = DRIVE_RESULTS_DIR / EXPERIMENT_NAME
preview_dir.mkdir(parents=True, exist_ok=True)
for f_name in ("test_seg_visualizations.png", "test_dice_distribution.png", "test_seg_summary.json", "test_seg_per_case.csv"):
    if Path(f_name).exists():
        shutil.copy2(f_name, preview_dir / f_name)

print(f"Da luu ket qua zip tai: {drive_zip}")
print(f"Da luu anh & JSON xem nhanh tai: {preview_dir}")

if not IS_KAGGLE:
    try:
        from google.colab import files

        files.download(OUTPUT_ZIP)
    except Exception:
        pass
"""
    )

    return notebook


def main() -> int:
    nb = build_notebook()
    OUT_NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_NB_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)
    print(f"Generated {OUT_NB_PATH} with {len(nb['cells'])} cells.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
