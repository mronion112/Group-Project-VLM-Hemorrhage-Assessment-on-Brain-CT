#!/usr/bin/env python3
"""Generate Notebook 03b: True 3D Volumetric 6-Class (0..5) Segmentation Ablation from Shared BHSD Bundle."""

from __future__ import annotations

import json
from pathlib import Path

BLOCK3_DIR = Path(__file__).resolve().parents[2]
OUT_NB_PATH = BLOCK3_DIR / "notebooks" / "03b_Block3_Segmentation_3D.ipynb"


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
        """# 03b - BLOCK 3: THUC NGHIEM PHAN DOAN 3D KHOI THAT (`spatial_dims=3` ABLATION)

Notebook nay danh rieng cho **cac mang tich chap 3D that (`spatial_dims=3`)** phan doan 6 lop (`0..5`: 5 mau + Whole-ICH) tu chinh goi du lieu `bhsd_processed_512.tar` da tao o **Notebook 01**, giup ban chay **Ablation so sanh truc tiep 2.5D (`03_Block3_Segmentation.ipynb`) voi 3D khoi that** tren cung tap chia `134 / 28 / 30`.

**Cac kien truc 3D co san (`ARCH_3D`):**
- `"segresnet3d"`: **MONAI SegResNet 3D** (Myronenko 2018, backbone 3D Residual U-Net cua NVIDIA; NVIDIA INSTANCE 2022 dat `0.5351`).
- `"segresnetds3d"`: **MONAI SegResNetDS 3D** (ban 3D kem Deep Supervision `dsdepth=3`).
- `"swinunetr3d"`: **MONAI SwinUNETR 3D** (Hatamizadeh et al. 2022, Vision Transformer 3D + `use_checkpoint=True`; NVIDIA INSTANCE 2022 dat `0.5891`, BHSD 2023 dat `16.89%`).

> **Vi sao khong co `DiNTS 3D`?** `DiNTS` la thuat toan NAS (Neural Architecture Search) gom 2 pha: phai tim kiem topo mang nhieu chuc gio tren cum nhieu GPU truoc khi train lai mang con. Voi 134 ca train va 1 GPU Colab/Modal, `DiNTS 3D` khong kha thi thuc nghiem va van thap hon `SegResNetDS 2.5D` (`0.6936` vs `0.7265` theo benchmark NVIDIA INSTANCE 2022).
>
> **Khuyen nghi phan cung:** Dung GPU **L4 / A100** (co the tang `PATCH_SIZE = (32, 256, 256)`). Tren **Kaggle `GPU T4 x2`** (hoac Colab T4), giu `PATCH_SIZE = (32, 192, 192)` va `BATCH_SIZE = 2`, bat `Internet = On` va bam **Add Input** gan Output cua Notebook 01 (chua `bhsd_processed_512.tar`)."""
    )

    # Cell 2: Experiment Config & Setup
    add_md(
        """## Buoc 1: Cau hinh thu nghiem 3D (Chinh sua thong so tai day truoc khi bam Run all)"""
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
from monai.inferers import sliding_window_inference
from monai.losses import DeepSupervisionLoss, DiceCELoss, DiceFocalLoss
from monai.networks.nets import SegResNet, SegResNetDS, SwinUNETR
from scipy.ndimage import binary_erosion, distance_transform_edt, label, zoom
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

# ==================== BANG CAU HINH THU NGHIEM 3D ====================
EXPERIMENT_NAME = "seg3d_segresnet3d_6cls"
ARCH_3D = "segresnet3d"    # Tuy chon: "segresnet3d", "segresnetds3d", "swinunetr3d"
LOSS_TYPE = "dice_ce"      # Tuy chon: "dice_ce", "dice_focal"

PATCH_SIZE = (32, 192, 192)  # Chia het cho 32. Tren L4/A100 co the tang len (32, 256, 256)
BATCH_SIZE = 2               # Giu 2 tren T4; co the tang 4 tren A100 neu dung segresnet3d
SAMPLES_PER_CASE = 4         # So 3D patch rut ra moi ca trong 1 epoch
POS_PATCH_PROB = 0.75        # Xac suat lay patch co tam la vung xuat huyet (foreground)
EDH_REPEAT = 2               # Nhan ban them luot lay mau cho ca co EDH (lop 1 hiem)

SW_BATCH_SIZE = 2            # Batch size cua cua so truot 3D luc inference
SW_OVERLAP = 0.25            # Ty le chong lap khi truot cua so 3D

NUM_EPOCHS = 80
VAL_INTERVAL = 4             # Danh gia Sliding Window 3D tren Validation moi 4 epoch
LR = 2e-4
SEED = 2026
USE_GOOGLE_DRIVE = True
CUSTOM_BUNDLE_TAR = ""       # De trong de tu dong tim; hoac dien duong dan cu the toi bhsd_processed_512.tar
# =====================================================================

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

assert ARCH_3D in ("segresnet3d", "segresnetds3d", "swinunetr3d"), f"ARCH_3D khong hop le: {ARCH_3D}"
assert all(s % 32 == 0 for s in PATCH_SIZE), f"PATCH_SIZE phai chia het cho 32, nhan duoc: {PATCH_SIZE}"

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
    f"Arch3D: {ARCH_3D} | Patch: {PATCH_SIZE} | Loss: {LOSS_TYPE}"
)
"""
    )

    # Cell 3: Unpack Shared Bundle
    add_md(
        """## Buoc 2: Nap nhanh goi du lieu dung chung `bhsd_processed_512.tar`

Tu dong tim `bhsd_processed_512.tar` trong Google Drive (Colab) hoac `/kaggle/working` + `/kaggle/input/**` (Kaggle), doc truc tiep `manifest.json`, `_x.npy` `(Z, 3, 512, 512)` va `_m.npy` `(Z, 512, 512)`."""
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

print(
    f"Da nap manifest 3D 6-lop: Train={len(valid_cases['train'])} ca | "
    f"Val={len(valid_cases['validation'])} ca | Test={len(valid_cases['test'])} ca"
)
"""
    )

    # Cell 4: 3D Patch Dataset + Padding Safety + 3D GPU Aug
    add_md(
        """## Buoc 3: Rut patch 3D `(3, D, H, W)` can bang Foreground/EDH & Tang cuong 3D tren GPU

Do chieu sau `Z` cua BHSD thuong khoang 20-36 lat (co ca it hon `32`), ham `pad_volume_3d` tu dong dem `0` phan cuoi neu kich thuoc nho hon `PATCH_SIZE`, dam bao khong bao gio loi kich thuoc."""
    )
    add_code(
        """def pad_volume_3d(x_cdhw: np.ndarray, m_dhw: np.ndarray | None, patch_size: tuple[int, int, int]):
    _, d, h, w = x_cdhw.shape
    pd, ph, pw = patch_size
    pad_d = max(0, pd - d)
    pad_h = max(0, ph - h)
    pad_w = max(0, pw - w)
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        x_cdhw = np.pad(x_cdhw, ((0, 0), (0, pad_d), (0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
        if m_dhw is not None:
            m_dhw = np.pad(m_dhw, ((0, pad_d), (0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
    return x_cdhw, m_dhw


class Seg3DPatchDataset(Dataset):
    def __init__(
        self,
        npy_dir: Path,
        case_ids: list[str],
        patch_size: tuple[int, int, int] = PATCH_SIZE,
        samples_per_case: int = SAMPLES_PER_CASE,
        pos_patch_prob: float = POS_PATCH_PROB,
        edh_repeat: int = EDH_REPEAT,
    ):
        self.npy_dir = npy_dir
        self.patch_size = patch_size
        self.pos_patch_prob = pos_patch_prob
        self._x_mmaps: dict[str, np.ndarray] = {}
        self._m_mmaps: dict[str, np.ndarray] = {}
        self.pos_coords: dict[str, np.ndarray] = {}
        self.edh_coords: dict[str, np.ndarray] = {}
        self.epoch_items: list[tuple[str, bool]] = []

        edh_cids = []
        for cid in case_ids:
            self._x_mmaps[cid] = np.load(npy_dir / f"{cid}_x.npy", mmap_mode="r")
            m_vol = np.load(npy_dir / f"{cid}_m.npy")
            self._m_mmaps[cid] = m_vol
            fg = np.argwhere(m_vol > 0)
            self.pos_coords[cid] = fg
            edh = np.argwhere(m_vol == 1)
            self.edh_coords[cid] = edh
            if len(edh) > 0:
                edh_cids.append(cid)

        self.base_case_ids = list(case_ids)
        self.edh_cids = edh_cids
        self.samples_per_case = samples_per_case
        self.edh_repeat = edh_repeat
        self.reshuffle_epoch()

    def reshuffle_epoch(self) -> None:
        items: list[tuple[str, bool]] = []
        for cid in self.base_case_ids:
            for _ in range(self.samples_per_case):
                items.append((cid, False))
        for _ in range(max(0, self.edh_repeat)):
            for cid in self.edh_cids:
                for _ in range(max(1, self.samples_per_case // 2)):
                    items.append((cid, True))
        random.shuffle(items)
        self.epoch_items = items

    def __len__(self) -> int:
        return len(self.epoch_items)

    def __getitem__(self, idx: int):
        cid, prefer_edh = self.epoch_items[idx]
        x_cdhw = np.transpose(self._x_mmaps[cid], (1, 0, 2, 3))
        m_dhw = self._m_mmaps[cid]
        x_cdhw, m_dhw = pad_volume_3d(x_cdhw, m_dhw, self.patch_size)

        _, d_len, h_len, w_len = x_cdhw.shape
        pd, ph, pw = self.patch_size

        fg_pool = self.edh_coords[cid] if (prefer_edh and len(self.edh_coords[cid]) > 0) else self.pos_coords[cid]
        if len(fg_pool) > 0 and (prefer_edh or random.random() < self.pos_patch_prob):
            cz, cy, cx = fg_pool[random.randrange(len(fg_pool))]
            z0 = max(0, min(int(cz) - pd // 2 + random.randint(-4, 4), d_len - pd))
            y0 = max(0, min(int(cy) - ph // 2 + random.randint(-24, 24), h_len - ph))
            x0 = max(0, min(int(cx) - pw // 2 + random.randint(-24, 24), w_len - pw))
        else:
            z0 = random.randint(0, max(0, d_len - pd))
            y0 = random.randint(0, max(0, h_len - ph))
            x0 = random.randint(0, max(0, w_len - pw))

        x_patch = np.array(x_cdhw[:, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw], copy=True)
        m_patch = np.array(m_dhw[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw], copy=True)[None, ...]
        return torch.from_numpy(x_patch), torch.from_numpy(m_patch)


def gpu_3d_augment_and_normalize(
    x_uint8_gpu: torch.Tensor,
    m_uint8_gpu: torch.Tensor | None = None,
    augment: bool = False,
):
    x = x_uint8_gpu.float().div_(255.0)
    m = m_uint8_gpu.float() if m_uint8_gpu is not None else None

    if augment:
        b_size = x.shape[0]
        for b in range(b_size):
            if random.random() < 0.5:
                x[b] = torch.flip(x[b], dims=[-1])
                if m is not None:
                    m[b] = torch.flip(m[b], dims=[-1])
            if random.random() < 0.5:
                x[b] = torch.flip(x[b], dims=[-3])
                if m is not None:
                    m[b] = torch.flip(m[b], dims=[-3])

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


train_3d_ds = Seg3DPatchDataset(
    NPY_DIR,
    valid_cases["train"],
    patch_size=PATCH_SIZE,
    samples_per_case=SAMPLES_PER_CASE,
    pos_patch_prob=POS_PATCH_PROB,
    edh_repeat=EDH_REPEAT,
)
train_3d_loader = DataLoader(train_3d_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
print(f"San sang 3D DataLoader: {len(train_3d_ds)} patches 3D/epoch | Ca co EDH={len(train_3d_ds.edh_cids)}")
"""
    )

    # Cell 5: 3D Architecture + Sliding Window Inference + Training Loop
    add_md(
        """## Buoc 4: Huan luyen mang phan doan 3D (`ARCH_3D` & `LOSS_TYPE`) & Sliding Window Validation

Trong pha danh gia Validation va Test, he thong chay `sliding_window_inference` kich thuoc `PATCH_SIZE` voi cua so chong lap Gaussian (`SW_OVERLAP`). Luu trong so tot nhat vao `best_{EXPERIMENT_NAME}.pth`."""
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


def predict_case_ich_and_subtype_3d(model: nn.Module, cid: str, use_tta: bool = False):
    x_vol = np.load(NPY_DIR / f"{cid}_x.npy", mmap_mode="r")
    x_cdhw = np.transpose(x_vol, (1, 0, 2, 3))
    _, orig_z, orig_h, orig_w = x_cdhw.shape
    x_pad, _ = pad_volume_3d(x_cdhw, None, PATCH_SIZE)

    vol_t = torch.from_numpy(np.array(x_pad, copy=True)).unsqueeze(0).to(device, non_blocking=True)
    vol_t = (vol_t.float().div_(255.0) - 0.5) / 0.5

    def _predict_main_logits(patch_in: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda"):
            out = model(patch_in)
            if isinstance(out, (list, tuple)):
                out = out[0]
        return out.float()

    model.eval()
    with torch.no_grad():
        logits = sliding_window_inference(
            inputs=vol_t,
            roi_size=PATCH_SIZE,
            sw_batch_size=SW_BATCH_SIZE,
            predictor=_predict_main_logits,
            overlap=SW_OVERLAP,
            mode="gaussian",
        )
        probs = torch.softmax(logits, dim=1)
        if use_tta:
            logits_f = sliding_window_inference(
                inputs=torch.flip(vol_t, dims=[-1]),
                roi_size=PATCH_SIZE,
                sw_batch_size=SW_BATCH_SIZE,
                predictor=_predict_main_logits,
                overlap=SW_OVERLAP,
                mode="gaussian",
            )
            probs_f = torch.flip(torch.softmax(logits_f, dim=1), dims=[-1])
            probs = 0.5 * (probs + probs_f)

    probs = probs[:, :, :orig_z, :orig_h, :orig_w]
    ich_prob = (1.0 - probs[0, 0]).half().cpu().numpy()
    best_sub = (1 + torch.argmax(probs[0, 1:], dim=0)).to(torch.uint8).cpu().numpy()
    return ich_prob, best_sub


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


def build_seg_model_3d(arch_name: str) -> nn.Module:
    if arch_name == "segresnet3d":
        return SegResNet(
            spatial_dims=3,
            init_filters=16,
            in_channels=3,
            out_channels=6,
            blocks_down=(1, 2, 2, 4),
            blocks_up=(1, 1, 1),
            norm="INSTANCE",
        )
    if arch_name == "segresnetds3d":
        return SegResNetDS(
            spatial_dims=3,
            init_filters=16,
            in_channels=3,
            out_channels=6,
            blocks_down=(1, 2, 2, 4),
            norm="INSTANCE",
            dsdepth=3,
        )
    if arch_name == "swinunetr3d":
        return SwinUNETR(
            in_channels=3,
            out_channels=6,
            feature_size=24,
            spatial_dims=3,
            use_checkpoint=True,
        )
    raise ValueError(f"Unsupported ARCH_3D: {arch_name}")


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


seg_model = build_seg_model_3d(ARCH_3D).to(device)
criterion_seg = build_seg_loss(LOSS_TYPE, use_ds=(ARCH_3D == "segresnetds3d"))

n_params_m = sum(p.numel() for p in seg_model.parameters()) / 1e6
WARMUP_EPOCHS = 5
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

print(
    f"Bat dau huan luyen 3D [{EXPERIMENT_NAME}] ({ARCH_3D}, {n_params_m:.2f}M params + {LOSS_TYPE}) "
    f"trong {NUM_EPOCHS} epochs..."
)
for epoch in range(1, NUM_EPOCHS + 1):
    train_3d_ds.reshuffle_epoch()
    seg_model.train()
    loss_sum = 0.0

    for x_u8, m_u8 in tqdm(train_3d_loader, desc=f"3D Ep {epoch}/{NUM_EPOCHS}", leave=False):
        x_b, m_b = gpu_3d_augment_and_normalize(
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
    avg_loss = loss_sum / len(train_3d_ds)
    train_loss_history.append((epoch, avg_loss))

    if epoch % VAL_INTERVAL == 0 or epoch == NUM_EPOCHS:
        pred_6cls_list = [
            compose_6cls_mask(*predict_case_ich_and_subtype_3d(seg_model, cid, use_tta=False), threshold=0.5, min_cc_voxels=0)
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

val_preds_raw = {cid: predict_case_ich_and_subtype_3d(seg_model, cid, use_tta=True) for cid in tqdm(val_cids, desc="Val 3D 2x TTA")}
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
    "arch": ARCH_3D,
    "spatial_dims": 3,
    "patch_size": list(PATCH_SIZE),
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

Su dung cung dinh dang JSON, CSV va NIfTI nhu Notebook 03 de doi chieu thang giua **2D**, **2.5D** va **3D**."""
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

    for cid in tqdm(sorted(case_ids), desc="Cham diem 3D 6-lop"):
        gt_zyx = np.load(NPY_DIR / f"{cid}_m.npy")
        meta = case_meta[cid]
        sx, sy, sz = meta["spacing_xyz_mm"]
        voxel_vol_mm3 = meta["voxel_vol_mm3"]

        ich_p, best_s = predict_case_ich_and_subtype_3d(model, cid, use_tta=True)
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

val_seg_summary = {"experiment_name": EXPERIMENT_NAME, "arch": ARCH_3D, "spatial_dims": 3, "patch_size": list(PATCH_SIZE), "threshold": BEST_TH, "min_cc_voxels": BEST_MIN_CC, "summary": summarize_6cls_rows(val_rows, val_gacc), "train_loss_history": train_loss_history, "val_dice_history": val_dice_history}
test_seg_summary = {"experiment_name": EXPERIMENT_NAME, "arch": ARCH_3D, "spatial_dims": 3, "patch_size": list(PATCH_SIZE), "threshold": BEST_TH, "min_cc_voxels": BEST_MIN_CC, "summary": summarize_6cls_rows(test_rows, test_gacc)}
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
    ich_p, best_s = predict_case_ich_and_subtype_3d(seg_model, cid, use_tta=True)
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
    ich_p, best_s = predict_case_ich_and_subtype_3d(seg_model, cid, use_tta=True)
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
