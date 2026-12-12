#!/usr/bin/env python3
"""Generate Notebook 02: Modular Classification Experiments from Shared BHSD Bundle."""

from __future__ import annotations

import json
from pathlib import Path

BLOCK3_DIR = Path(__file__).resolve().parents[2]
OUT_NB_PATH = BLOCK3_DIR / "notebooks" / "02_Block3_Classification.ipynb"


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
        """# 02 - BLOCK 3: THUC NGHIEM PHAN LOAI (MODULAR CLASSIFICATION)

Notebook nay **chi lam nhiem vu huan luyen va thu nghiem Phan loai** tu goi du lieu `bhsd_processed_512.tar` da tao o **Notebook 01** (khong can tai lai BHSD hay cat lai cua so CT).

**Cac tuy chon de thu nhieu phuong phap khac nhau:**
- Doi ten **`EXPERIMENT_NAME`** de luu rieng tung dot chay (khong de len ket qua cu).
- Doi **`BACKBONE`**: `"resnet34"`, `"resnet50"`, `"densenet121"`, `"convnext_tiny"`, hoac `"efficientnet_b0"`.
- Bat/tat **`USE_STAGE2_SEQ`** (`True`: ghep them SequenceModel `Dilated Conv1D + Bi-GRU`; `False`: chi chay Stage 1 don le de so sanh).
- Ket qua cuoi tu dong khoa nguong tren 28 ca Validation, cham 30 ca Test va luu file `results_<EXPERIMENT_NAME>.zip` (cung anh xem truoc) ve **Google Drive** (Colab) hoac **`/kaggle/working/results_classification/`** (Kaggle).

> **Huong dan nhanh neu chay tren Kaggle:** Chon `Accelerator = GPU T4 x2` (tranh P100), bat `Internet = On`, bam **Add Input** gan Output cua Notebook 01 (chua `bhsd_processed_512.tar`) roi bam **Run All**."""
    )

    # Cell 2: Experiment Config & Setup
    add_md(
        """## Buoc 1: Cau hinh thu nghiem (Chinh sua thong so tai day truoc khi bam Run all)"""
    )
    add_code(
        """!pip install -q scikit-learn tqdm matplotlib

import csv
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
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from tqdm.auto import tqdm

# ==================== BANG CAU HINH THU NGHIEM ====================
EXPERIMENT_NAME = "cls_resnet34_seq"
BACKBONE = "resnet34"  # Tuy chon: "resnet34", "resnet50", "densenet121", "convnext_tiny", "efficientnet_b0"
USE_STAGE2_SEQ = True  # True = Stage 1 + Stage 2 (Bi-GRU + Dilated Conv1D); False = chi Stage 1

NUM_EPOCHS_STAGE1 = 15
NUM_EPOCHS_STAGE2 = 40
BATCH_SIZE = 16
LR_STAGE1 = 3e-4
LR_STAGE2 = 5e-4
SEED = 2026
USE_GOOGLE_DRIVE = True
CUSTOM_BUNDLE_TAR = ""  # De trong de tu dong tim; hoac dien duong dan cu the toi bhsd_processed_512.tar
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
print(f"Moi truong: {'Kaggle' if IS_KAGGLE else 'Colab/Local'} | GPU: {gpu_name} | Exp: {EXPERIMENT_NAME} | Backbone: {BACKBONE}")
"""
    )

    # Cell 3: Fast unpack shared bundle
    add_md(
        """## Buoc 2: Nap nhanh goi du lieu dung chung `bhsd_processed_512.tar`

Tu dong tim `bhsd_processed_512.tar` trong Google Drive (Colab) hoac `/kaggle/working` + `/kaggle/input/**` (Kaggle), xa ra o cuc bo (~20 giay)."""
    )
    add_code(
        """if IS_KAGGLE:
    CACHE_ROOT = Path("/kaggle/tmp/bhsd_cache")
    RUN_DIR = Path(f"/kaggle/tmp/runs/{EXPERIMENT_NAME}")
    DRIVE_RESULTS_DIR = Path("/kaggle/working/results_classification")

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
    DRIVE_RESULTS_DIR = DRIVE_DATA_DIR / "results_classification"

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
SUBTYPE_NAMES = manifest["cls_label_names"]

train_set = set(valid_cases["train"])
val_set = set(valid_cases["validation"])
test_set = set(valid_cases["test"])
assert train_set.isdisjoint(val_set) and train_set.isdisjoint(test_set) and val_set.isdisjoint(test_set)

for sp in ("train", "validation", "test"):
    for cid in valid_cases[sp]:
        assert (NPY_DIR / f"{cid}_x.npy").exists() and (NPY_DIR / f"{cid}_y.npy").exists(), f"Thieu file .npy cua {cid}"

print(
    f"Da nap manifest hop le (0% trung benh nhan): "
    f"Train={len(valid_cases['train'])} | Val={len(valid_cases['validation'])} | Test={len(valid_cases['test'])}"
)
"""
    )

    # Cell 4: Dataset + GPU Augmentation
    add_md(
        """## Buoc 3: DataLoader 2.5D doc thang bang `mmap_mode="r"` va tang cuong tren GPU

Doc truc tiep `_x.npy` (ghep 3 lat `(z-1, z, z+1)` thanh 9 kenh) va `_y.npy` voi `num_workers=0`, chuyen `uint8` len GPU roi moi xoay `±10°`, lat ngang, chuan hoa ImageNet."""
    )
    add_code(
        """IMAGENET_MEAN_GPU = torch.tensor(
    [0.485, 0.456, 0.406] * 3, dtype=torch.float32, device=device
).view(1, 9, 1, 1)
IMAGENET_STD_GPU = torch.tensor(
    [0.229, 0.224, 0.225] * 3, dtype=torch.float32, device=device
).view(1, 9, 1, 1)


def build_case_slice_index(case_ids: list[str], npy_dir: Path):
    index_items = []
    all_labels = []
    for cid in case_ids:
        y = np.load(npy_dir / f"{cid}_y.npy")
        z_len = y.shape[0]
        for z in range(z_len):
            index_items.append((cid, z, z_len))
        all_labels.append(y)
    return index_items, np.concatenate(all_labels, axis=0)


class Stage1Slice25DDataset(Dataset):
    def __init__(self, index_items: list[tuple[str, int, int]], npy_dir: Path):
        self.index_items = index_items
        self._x_mmaps: dict[str, np.ndarray] = {}
        self._y_arrays: dict[str, np.ndarray] = {}
        for cid, _, _ in index_items:
            if cid not in self._x_mmaps:
                self._x_mmaps[cid] = np.load(npy_dir / f"{cid}_x.npy", mmap_mode="r")
                self._y_arrays[cid] = np.load(npy_dir / f"{cid}_y.npy")

    def __len__(self) -> int:
        return len(self.index_items)

    def __getitem__(self, idx: int):
        cid, z, z_len = self.index_items[idx]
        x_vol = self._x_mmaps[cid]
        y_vol = self._y_arrays[cid]
        z_prev = max(0, z - 1)
        z_next = min(z_len - 1, z + 1)
        x_9ch_uint8 = np.concatenate([x_vol[z_prev], x_vol[z], x_vol[z_next]], axis=0)
        return torch.from_numpy(x_9ch_uint8), torch.from_numpy(y_vol[z].copy())


def gpu_augment_and_normalize(x_uint8_gpu: torch.Tensor, augment: bool) -> torch.Tensor:
    x = x_uint8_gpu.float().div_(255.0)
    if augment:
        b_size = x.shape[0]
        z_perm = torch.tensor([6, 7, 8, 3, 4, 5, 0, 1, 2], device=x.device)
        theta = torch.zeros((b_size, 2, 3), dtype=torch.float32, device=x.device)
        for b in range(b_size):
            if random.random() < 0.5:
                x[b] = x[b, z_perm]
            if random.random() < 0.5:
                x[b] = torch.flip(x[b], dims=[-1])
            ang = math.radians(random.uniform(-10.0, 10.0))
            inv_s = 1.0 / random.uniform(0.95, 1.05)
            cos_a = math.cos(ang) * inv_s
            sin_a = math.sin(ang) * inv_s
            tx = random.uniform(-0.08, 0.08)
            ty = random.uniform(-0.08, 0.08)
            theta[b, 0, 0] = cos_a
            theta[b, 0, 1] = -sin_a
            theta[b, 0, 2] = tx
            theta[b, 1, 0] = sin_a
            theta[b, 1, 1] = cos_a
            theta[b, 1, 2] = ty
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return (x - IMAGENET_MEAN_GPU) / IMAGENET_STD_GPU


train_items, train_y_matrix = build_case_slice_index(valid_cases["train"], NPY_DIR)
val_items, val_y_matrix = build_case_slice_index(valid_cases["validation"], NPY_DIR)

pos_counts = train_y_matrix.sum(axis=0)
neg_counts = train_y_matrix.shape[0] - pos_counts
capped_pos_weight = np.clip(neg_counts / np.maximum(pos_counts, 1.0), 1.0, 8.0).astype(np.float32)

print(f"Tong lat cat: Train={len(train_items)} | Val={len(val_items)}")
for name, p_cnt, pw in zip(SUBTYPE_NAMES, pos_counts, capped_pos_weight):
    print(f"  - {name:8s}: {int(p_cnt):4d}/{len(train_items)} | pos_weight={pw:.2f}")

train_ds = Stage1Slice25DDataset(train_items, NPY_DIR)
val_ds = Stage1Slice25DDataset(val_items, NPY_DIR)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
"""
    )

    # Cell 5: Configurable Stage 1 Backbone Factory + Training + 2x TTA Feature Extraction
    add_md(
        """## Buoc 4: Huan luyen Stage 1 theo `BACKBONE` da chon & Trich xuat 2x TTA

Ho tro 5 kien truc 2.5D (tu dong mo rong lop conv dau tu 3 kenh -> 9 kenh):
`resnet34` (512d), `resnet50` (2048d), `densenet121` (1024d), `convnext_tiny` (768d), `efficientnet_b0` (1280d)."""
    )
    add_code(
        """def safe_auroc(y_true: np.ndarray, y_score: np.ndarray):
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_score))


def safe_auprc(y_true: np.ndarray, y_score: np.ndarray):
    if len(np.unique(y_true)) < 2:
        return None
    return float(average_precision_score(y_true, y_score))


def _adapt_conv2d_in_channels(old_conv: nn.Conv2d, in_channels: int = 9) -> nn.Conv2d:
    new_conv = nn.Conv2d(
        in_channels,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        dilation=old_conv.dilation,
        groups=old_conv.groups,
        bias=(old_conv.bias is not None),
    )
    with torch.no_grad():
        repeats = in_channels // old_conv.in_channels
        new_conv.weight.copy_(old_conv.weight.repeat(1, repeats, 1, 1) / float(repeats))
        if old_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)
    return new_conv


class Stage1Classifier25D(nn.Module):
    def __init__(self, backbone_name: str = "resnet34", in_channels: int = 9, num_classes: int = 6):
        super().__init__()
        self.backbone_name = backbone_name
        if backbone_name == "resnet34":
            net = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
            net.conv1 = _adapt_conv2d_in_channels(net.conv1, in_channels)
            self.encoder = nn.Sequential(*list(net.children())[:-1])
            self.feat_dim = 512
        elif backbone_name == "resnet50":
            net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            net.conv1 = _adapt_conv2d_in_channels(net.conv1, in_channels)
            self.encoder = nn.Sequential(*list(net.children())[:-1])
            self.feat_dim = 2048
        elif backbone_name == "densenet121":
            net = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
            net.features.conv0 = _adapt_conv2d_in_channels(net.features.conv0, in_channels)
            self.encoder = nn.Sequential(net.features, nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d((1, 1)))
            self.feat_dim = 1024
        elif backbone_name == "convnext_tiny":
            net = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
            net.features[0][0] = _adapt_conv2d_in_channels(net.features[0][0], in_channels)
            self.encoder = nn.Sequential(net.features, nn.AdaptiveAvgPool2d((1, 1)))
            self.feat_dim = 768
        elif backbone_name == "efficientnet_b0":
            net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
            net.features[0][0] = _adapt_conv2d_in_channels(net.features[0][0], in_channels)
            self.encoder = nn.Sequential(net.features, nn.AdaptiveAvgPool2d((1, 1)))
            self.feat_dim = 1280
        else:
            raise ValueError(f"Unsupported BACKBONE: {backbone_name}")

        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(self.feat_dim, num_classes)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        feat = self.encoder(x).flatten(1)
        logits = self.fc(self.dropout(feat))
        if return_features:
            return logits, feat
        return logits


def build_25d_classifier(backbone_name: str, in_channels: int = 9, num_classes: int = 6) -> Stage1Classifier25D:
    return Stage1Classifier25D(backbone_name=backbone_name, in_channels=in_channels, num_classes=num_classes)


RSNA_CLASS_WEIGHTS = torch.tensor([2.0, 1.0, 1.0, 1.0, 1.0, 1.0], device=device)
POS_WEIGHT_TENSOR = torch.from_numpy(capped_pos_weight).to(device)


def rsna_weighted_bce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    per_elem = F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=POS_WEIGHT_TENSOR, reduction="none"
    )
    weighted = per_elem * RSNA_CLASS_WEIGHTS
    return weighted.sum(dim=-1).mean() / RSNA_CLASS_WEIGHTS.sum()


stage1_model = build_25d_classifier(BACKBONE, in_channels=9, num_classes=6).to(device)
optimizer_s1 = torch.optim.AdamW(stage1_model.parameters(), lr=LR_STAGE1, weight_decay=1e-4)
scheduler_s1 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_s1, T_max=NUM_EPOCHS_STAGE1)
scaler_s1 = torch.amp.GradScaler("cuda")

best_s1_auc = -1.0
print(f"Bat dau train Stage 1 ({BACKBONE}, feat_dim={stage1_model.feat_dim}) trong {NUM_EPOCHS_STAGE1} epochs...")

for epoch in range(1, NUM_EPOCHS_STAGE1 + 1):
    stage1_model.train()
    train_loss_sum = 0.0
    for x_b, y_b in tqdm(train_loader, desc=f"S1 Epoch {epoch}/{NUM_EPOCHS_STAGE1}", leave=False):
        x_b = gpu_augment_and_normalize(x_b.to(device, non_blocking=True), augment=True)
        y_b = y_b.to(device, non_blocking=True)
        optimizer_s1.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            logits = stage1_model(x_b)
            loss = rsna_weighted_bce(logits, y_b)
        scaler_s1.scale(loss).backward()
        scaler_s1.step(optimizer_s1)
        scaler_s1.update()
        train_loss_sum += float(loss.item()) * x_b.size(0)
    scheduler_s1.step()

    stage1_model.eval()
    val_preds, val_targets = [], []
    with torch.no_grad():
        for x_b, y_b in val_loader:
            x_b = gpu_augment_and_normalize(x_b.to(device, non_blocking=True), augment=False)
            with torch.amp.autocast("cuda"):
                probs = torch.sigmoid(stage1_model(x_b))
            val_preds.append(probs.cpu().numpy())
            val_targets.append(y_b.numpy())

    val_preds_np = np.concatenate(val_preds, axis=0)
    val_targets_np = np.concatenate(val_targets, axis=0)
    aucs = [safe_auroc(val_targets_np[:, c], val_preds_np[:, c]) for c in range(6)]
    valid_aucs = [a for a in aucs if a is not None]
    mean_auc = float(np.mean(valid_aucs)) if valid_aucs else 0.0
    auc_str = " | ".join(
        f"{SUBTYPE_NAMES[c]}:{aucs[c]:.3f}" if aucs[c] is not None else f"{SUBTYPE_NAMES[c]}:N/A"
        for c in range(6)
    )
    print(
        f"Epoch {epoch:2d}/{NUM_EPOCHS_STAGE1} | Loss: {train_loss_sum / len(train_ds):.4f} | "
        f"Val Slice Mean AUROC: {mean_auc:.4f} [{auc_str}]"
    )
    if mean_auc > best_s1_auc:
        best_s1_auc = mean_auc
        torch.save(stage1_model.state_dict(), "best_stage1_25d.pth")
        print(f"  -> Da luu best_stage1_25d.pth (Val Mean AUROC = {best_s1_auc:.4f})")

stage1_model.load_state_dict(torch.load("best_stage1_25d.pth", map_location=device))
stage1_model.eval()


def build_case_9ch_uint8(x_vol_uint8: np.ndarray) -> torch.Tensor:
    z_len = x_vol_uint8.shape[0]
    slices_9ch = []
    for z in range(z_len):
        z_prev = max(0, z - 1)
        z_next = min(z_len - 1, z + 1)
        slices_9ch.append(np.concatenate([x_vol_uint8[z_prev], x_vol_uint8[z], x_vol_uint8[z_next]], axis=0))
    return torch.from_numpy(np.stack(slices_9ch, axis=0))


def extract_split_features(case_ids: list[str]) -> dict:
    out_dict = {}
    with torch.no_grad():
        for cid in tqdm(case_ids, desc="Trich xuat 2x TTA", leave=False):
            x_vol = np.load(NPY_DIR / f"{cid}_x.npy", mmap_mode="r")
            y_vol = np.load(NPY_DIR / f"{cid}_y.npy")
            x_9ch_uint8 = build_case_9ch_uint8(x_vol)
            feats_list, probs_list = [], []
            for start in range(0, x_9ch_uint8.shape[0], BATCH_SIZE):
                batch_u8 = x_9ch_uint8[start : start + BATCH_SIZE].to(device, non_blocking=True)
                batch = gpu_augment_and_normalize(batch_u8, augment=False)
                batch_flip = torch.flip(batch, dims=[-1])
                with torch.amp.autocast("cuda"):
                    l1, f1 = stage1_model(batch, return_features=True)
                    l2, f2 = stage1_model(batch_flip, return_features=True)
                    probs = 0.5 * (torch.sigmoid(l1) + torch.sigmoid(l2))
                    feats = 0.5 * (f1 + f2)
                probs_list.append(probs.float().cpu())
                feats_list.append(feats.float().cpu())
            out_dict[cid] = {
                "feats": torch.cat(feats_list, dim=0),
                "probs": torch.cat(probs_list, dim=0),
                "y": torch.from_numpy(y_vol.copy()).float(),
            }
    return out_dict


stage1_features = {sp: extract_split_features(valid_cases[sp]) for sp in ("train", "validation", "test")}
torch.save(stage1_features, "stage1_features.pt")
print("Da trich xuat xong dac trung 2x TTA!")
"""
    )

    # Cell 6: Optional Stage 2 SequenceModel
    add_md(
        """## Buoc 5: Huan luyen Stage 2 (`SeuTaoSequenceModel`) & Chon phuong an tot nhat tren Validation

Neu `USE_STAGE2_SEQ = True`, train mo hinh chuoi 3D (`Dilated Conv1D + Bi-GRU 2 lop`) trong `NUM_EPOCHS_STAGE2` epochs va so sanh `stage1` vs `stage2` vs `blend` tren 28 ca Validation. Neu `USE_STAGE2_SEQ = False`, bo qua buoc nay va chi danh gia Stage 1 don le."""
    )
    add_code(
        """class SeuTaoSequenceModel(nn.Module):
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


def aggregate_case_scores(slice_probs: np.ndarray, agg_mode: str = "max") -> np.ndarray:
    if agg_mode == "max":
        return np.max(slice_probs, axis=0)
    if agg_mode == "top2_mean":
        k = min(2, slice_probs.shape[0])
        return np.mean(np.sort(slice_probs, axis=0)[-k:, :], axis=0)
    raise ValueError(f"Unknown agg_mode: {agg_mode}")


def eval_split_auroc(feat_dict: dict, seq_model: nn.Module | None, mode: str = "stage1", agg_mode: str = "max"):
    all_slice_y, all_slice_p, all_case_y, all_case_p = [], [], [], []
    if seq_model is not None:
        seq_model.eval()
    with torch.no_grad():
        for cid, item in feat_dict.items():
            s1_p = item["probs"].numpy()
            y_np = item["y"].numpy()
            if mode == "stage1" or seq_model is None:
                p_use = s1_p
            else:
                feats = item["feats"].unsqueeze(0).to(device)
                s1_probs = item["probs"].unsqueeze(0).to(device)
                z_len = feats.shape[1]
                rel_z = torch.linspace(0.0, 1.0, z_len, device=device).view(1, z_len, 1)
                out_logits, _ = seq_model(feats, s1_probs, rel_z)
                s2_p = torch.sigmoid(out_logits).squeeze(0).cpu().numpy()
                p_use = s2_p if mode == "stage2" else 0.5 * (s1_p + s2_p)

            all_slice_y.append(y_np)
            all_slice_p.append(p_use)
            all_case_y.append((np.max(y_np, axis=0) > 0.5).astype(np.float32))
            all_case_p.append(aggregate_case_scores(p_use, agg_mode=agg_mode))

    sy = np.concatenate(all_slice_y, axis=0)
    sp = np.concatenate(all_slice_p, axis=0)
    cy = np.stack(all_case_y, axis=0)
    cp = np.stack(all_case_p, axis=0)

    slice_aucs = [safe_auroc(sy[:, c], sp[:, c]) for c in range(6)]
    case_sub_aucs = [safe_auroc(cy[:, c], cp[:, c]) for c in range(1, 6)]
    mean_s = float(np.mean([a for a in slice_aucs if a is not None]))
    mean_c = float(np.mean([a for a in case_sub_aucs if a is not None]))
    return 0.5 * (mean_s + mean_c), mean_s, mean_c


seq_model = None
candidate_modes = ("stage1",)

if USE_STAGE2_SEQ:
    seq_model = SeuTaoSequenceModel(feat_dim=stage1_model.feat_dim, hidden_dim=128, num_classes=6).to(device)
    optimizer_s2 = torch.optim.AdamW(seq_model.parameters(), lr=LR_STAGE2, weight_decay=1e-2)
    scheduler_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_s2, T_max=NUM_EPOCHS_STAGE2)

    train_cids = list(stage1_features["train"].keys())
    best_s2_combined = -1.0
    print(f"Bat dau train Stage 2 (SeuTaoSequenceModel, in_feat={stage1_model.feat_dim}) trong {NUM_EPOCHS_STAGE2} epochs...")
    for epoch in range(1, NUM_EPOCHS_STAGE2 + 1):
        seq_model.train()
        random.shuffle(train_cids)
        total_loss = 0.0
        for cid in train_cids:
            item = stage1_features["train"][cid]
            feats = item["feats"].clone()
            s1_probs = item["probs"].clone()
            y_seq = item["y"].clone()
            z_len = feats.shape[0]
            if z_len < 2:
                continue
            if random.random() < 0.5:
                feats = torch.flip(feats, dims=[0])
                s1_probs = torch.flip(s1_probs, dims=[0])
                y_seq = torch.flip(y_seq, dims=[0])
            feats = feats + torch.randn_like(feats) * 0.03
            if random.random() < 0.3:
                s1_probs = torch.zeros_like(s1_probs)

            rel_z = torch.linspace(0.0, 1.0, z_len).view(1, z_len, 1).to(device)
            optimizer_s2.zero_grad(set_to_none=True)
            out_logits, out0_logits = seq_model(
                feats.unsqueeze(0).to(device), s1_probs.unsqueeze(0).to(device), rel_z
            )
            loss = rsna_weighted_bce(out_logits.squeeze(0), y_seq.to(device)) + 0.5 * rsna_weighted_bce(
                out0_logits.squeeze(0), y_seq.to(device)
            )
            loss.backward()
            optimizer_s2.step()
            total_loss += float(loss.item())
        scheduler_s2.step()

        comb, s_auc, c_auc = eval_split_auroc(stage1_features["validation"], seq_model, mode="stage2", agg_mode="max")
        if epoch % 5 == 0 or epoch == NUM_EPOCHS_STAGE2 or comb > best_s2_combined:
            print(
                f"Epoch {epoch:2d}/{NUM_EPOCHS_STAGE2} | Loss: {total_loss / len(train_cids):.4f} | "
                f"Val Slice={s_auc:.4f} | Val Case 5-Sub={c_auc:.4f} | Combined={comb:.4f}"
            )
        if comb > best_s2_combined:
            best_s2_combined = comb
            torch.save(seq_model.state_dict(), "best_stage2_seq.pth")

    seq_model.load_state_dict(torch.load("best_stage2_seq.pth", map_location=device))
    seq_model.eval()
    candidate_modes = ("stage1", "stage2", "blend")
else:
    print("USE_STAGE2_SEQ = False -> Bo qua Stage 2, chi danh gia Stage 1 don le.")

best_cfg = None
best_cfg_score = -1.0
for m in candidate_modes:
    for agg in ("max", "top2_mean"):
        comb, s_auc, c_auc = eval_split_auroc(stage1_features["validation"], seq_model, mode=m, agg_mode=agg)
        print(f"  - mode={m:6s} | agg={agg:9s} -> Val Slice={s_auc:.4f} | Val Case={c_auc:.4f} | Combined={comb:.4f}")
        if comb > best_cfg_score:
            best_cfg_score = comb
            best_cfg = (m, agg)

SELECTED_MODE, SELECTED_AGG = best_cfg
print(f"CHOT TREN VALIDATION: mode='{SELECTED_MODE}', agg='{SELECTED_AGG}' (Combined={best_cfg_score:.4f})")
"""
    )

    # Cell 7: Threshold Locking, Test Evaluation, ROC Plots & Packaging
    add_md(
        """## Buoc 6: Khoa nguong tren Validation, cham 30 ca Test va luu ket qua thu nghiem"""
    )
    add_code(
        """def predict_split(feat_dict: dict, seq_model: nn.Module | None, mode: str, agg_mode: str):
    cids = sorted(feat_dict.keys())
    slice_y_list, slice_p_list, case_y_list, case_p_list = [], [], [], []
    with torch.no_grad():
        for cid in cids:
            item = feat_dict[cid]
            s1_p = item["probs"].numpy()
            y_np = item["y"].numpy()
            if mode == "stage1" or seq_model is None:
                p_use = s1_p
            else:
                feats = item["feats"].unsqueeze(0).to(device)
                s1_probs = item["probs"].unsqueeze(0).to(device)
                z_len = feats.shape[1]
                rel_z = torch.linspace(0.0, 1.0, z_len, device=device).view(1, z_len, 1)
                out_logits, _ = seq_model(feats, s1_probs, rel_z)
                s2_p = torch.sigmoid(out_logits).squeeze(0).cpu().numpy()
                p_use = s2_p if mode == "stage2" else 0.5 * (s1_p + s2_p)

            slice_y_list.append(y_np)
            slice_p_list.append(p_use)
            case_y_list.append((np.max(y_np, axis=0) > 0.5).astype(int))
            case_p_list.append(aggregate_case_scores(p_use, agg_mode=agg_mode))
    return (
        cids,
        np.concatenate(slice_y_list, axis=0).astype(int),
        np.concatenate(slice_p_list, axis=0),
        np.stack(case_y_list, axis=0).astype(int),
        np.stack(case_p_list, axis=0),
    )


def find_best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray, default_th: float = 0.5) -> float:
    if len(np.unique(y_true)) < 2:
        return float(default_th)
    best_th, best_f1 = default_th, -1.0
    for tau in np.arange(0.10, 0.91, 0.02):
        score = f1_score(y_true, (y_score >= tau).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_th = float(round(float(tau), 2))
    return best_th


def compute_binary_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict:
    pred = (y_score >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    tn = int(np.sum((pred == 0) & (y_true == 0)))
    pos_total = int(np.sum(y_true == 1))
    neg_total = int(np.sum(y_true == 0))
    return {
        "auroc": safe_auroc(y_true, y_score),
        "auprc": safe_auprc(y_true, y_score),
        "sensitivity": tp / pos_total if pos_total > 0 else None,
        "specificity": tn / neg_total if neg_total > 0 else None,
        "f1": float(f1_score(y_true, pred, zero_division=0)) if pos_total > 0 else None,
        "threshold": float(threshold),
        "support_pos": pos_total,
        "support_total": int(len(y_true)),
    }


def fmt_metric(val) -> str:
    return "N/A (1 class)" if val is None else f"{val:.4f}"


_, val_sy, val_sp, val_cy, val_cp = predict_split(stage1_features["validation"], seq_model, SELECTED_MODE, SELECTED_AGG)
locked_slice_thresholds = {SUBTYPE_NAMES[c]: find_best_f1_threshold(val_sy[:, c], val_sp[:, c], 0.5) for c in range(6)}
locked_case_thresholds = {"Any_ICH": locked_slice_thresholds["Any_ICH"]}
for c in range(1, 6):
    locked_case_thresholds[SUBTYPE_NAMES[c]] = find_best_f1_threshold(val_cy[:, c], val_cp[:, c], 0.5)

locked_payload = {
    "experiment_name": EXPERIMENT_NAME,
    "backbone": BACKBONE,
    "use_stage2_seq": USE_STAGE2_SEQ,
    "selected_mode": SELECTED_MODE,
    "selected_agg": SELECTED_AGG,
    "slice_thresholds": locked_slice_thresholds,
    "case_thresholds": locked_case_thresholds,
}
Path("locked_thresholds.json").write_text(json.dumps(locked_payload, indent=2), encoding="utf-8")

val_summary = {
    "slice_level": {SUBTYPE_NAMES[c]: compute_binary_metrics(val_sy[:, c], val_sp[:, c], locked_slice_thresholds[SUBTYPE_NAMES[c]]) for c in range(6)},
    "case_level": {SUBTYPE_NAMES[c]: compute_binary_metrics(val_cy[:, c], val_cp[:, c], locked_case_thresholds[SUBTYPE_NAMES[c]]) for c in range(6)},
}
Path("val_metrics_summary.json").write_text(json.dumps(val_summary, indent=2), encoding="utf-8")

test_cids, test_sy, test_sp, test_cy, test_cp = predict_split(stage1_features["test"], seq_model, SELECTED_MODE, SELECTED_AGG)
test_summary = {
    "experiment_name": EXPERIMENT_NAME,
    "backbone": BACKBONE,
    "use_stage2_seq": USE_STAGE2_SEQ,
    "selected_mode": SELECTED_MODE,
    "selected_agg": SELECTED_AGG,
    "num_test_cases": len(test_cids),
    "num_test_slices": int(test_sy.shape[0]),
    "slice_level": {SUBTYPE_NAMES[c]: compute_binary_metrics(test_sy[:, c], test_sp[:, c], locked_slice_thresholds[SUBTYPE_NAMES[c]]) for c in range(6)},
    "case_level": {SUBTYPE_NAMES[c]: compute_binary_metrics(test_cy[:, c], test_cp[:, c], locked_case_thresholds[SUBTYPE_NAMES[c]]) for c in range(6)},
}
sub_case_f1s = [test_summary["case_level"][SUBTYPE_NAMES[c]]["f1"] for c in range(1, 6) if test_summary["case_level"][SUBTYPE_NAMES[c]]["f1"] is not None]
sub_case_aucs = [test_summary["case_level"][SUBTYPE_NAMES[c]]["auroc"] for c in range(1, 6) if test_summary["case_level"][SUBTYPE_NAMES[c]]["auroc"] is not None]
test_summary["case_level_5subtype_macro_f1"] = float(np.mean(sub_case_f1s)) if sub_case_f1s else None
test_summary["case_level_5subtype_mean_auroc"] = float(np.mean(sub_case_aucs)) if sub_case_aucs else None
Path("test_metrics_summary.json").write_text(json.dumps(test_summary, indent=2), encoding="utf-8")

print("=" * 92)
print(f"TEST SLICE-LEVEL [{EXPERIMENT_NAME}] ({test_sy.shape[0]} lat / {len(test_cids)} ca)")
for c in range(6):
    name = SUBTYPE_NAMES[c]
    m = test_summary["slice_level"][name]
    print(f"  {name:<8s}: AUROC={fmt_metric(m['auroc'])} | AUPRC={fmt_metric(m['auprc'])} | Sens={fmt_metric(m['sensitivity'])} | Spec={fmt_metric(m['specificity'])} | F1={fmt_metric(m['f1'])}")

print(f"TEST CASE-LEVEL  [{EXPERIMENT_NAME}] (5-Sub AUROC={fmt_metric(test_summary['case_level_5subtype_mean_auroc'])}, Macro-F1={fmt_metric(test_summary['case_level_5subtype_macro_f1'])})")
for c in range(6):
    name = SUBTYPE_NAMES[c]
    m = test_summary["case_level"][name]
    print(f"  {name:<8s}: AUROC={fmt_metric(m['auroc'])} | Sens={fmt_metric(m['sensitivity'])} | Spec={fmt_metric(m['specificity'])} | F1={fmt_metric(m['f1'])}")
print("=" * 92)

csv_cols = ["case_id"] + [f"{p}_{name}" for name in SUBTYPE_NAMES for p in ("gt", "prob", "pred")]
with open("test_case_predictions.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=csv_cols)
    writer.writeheader()
    for i, cid in enumerate(test_cids):
        row = {"case_id": cid}
        for c, name in enumerate(SUBTYPE_NAMES):
            p_val = float(test_cp[i, c])
            row[f"gt_{name}"] = int(test_cy[i, c])
            row[f"prob_{name}"] = round(p_val, 6)
            row[f"pred_{name}"] = int(p_val >= locked_case_thresholds[name])
        writer.writerow(row)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for c in range(6):
    name = SUBTYPE_NAMES[c]
    auc_v = test_summary["slice_level"][name]["auroc"]
    if auc_v is not None:
        fpr, tpr, _ = roc_curve(test_sy[:, c], test_sp[:, c])
        axes[0].plot(fpr, tpr, label=f"{name} (AUROC={auc_v:.3f})")
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
axes[0].set_title(f"[{EXPERIMENT_NAME}] Test Slice ROC (n={test_sy.shape[0]})")
axes[0].legend(loc="lower right")
axes[0].grid(alpha=0.3)

for c in range(1, 6):
    name = SUBTYPE_NAMES[c]
    auc_v = test_summary["case_level"][name]["auroc"]
    if auc_v is not None:
        fpr, tpr, _ = roc_curve(test_cy[:, c], test_cp[:, c])
        axes[1].plot(fpr, tpr, label=f"{name} (AUROC={auc_v:.3f})")
axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5)
axes[1].set_title(f"[{EXPERIMENT_NAME}] Test Case ROC (n={len(test_cids)})")
axes[1].legend(loc="lower right")
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig("test_roc_curves.png", dpi=200, bbox_inches="tight")
plt.show()

OUTPUT_ZIP = f"results_{EXPERIMENT_NAME}.zip"
pack_files = [
    "best_stage1_25d.pth",
    "locked_thresholds.json",
    "val_metrics_summary.json",
    "test_metrics_summary.json",
    "test_case_predictions.csv",
    "test_roc_curves.png",
]
if USE_STAGE2_SEQ and Path("best_stage2_seq.pth").exists():
    pack_files.insert(1, "best_stage2_seq.pth")

pack_zip(Path(OUTPUT_ZIP), pack_files)
drive_zip = DRIVE_RESULTS_DIR / OUTPUT_ZIP
if Path(OUTPUT_ZIP).resolve() != drive_zip.resolve():
    shutil.copy2(OUTPUT_ZIP, drive_zip)

preview_dir = DRIVE_RESULTS_DIR / EXPERIMENT_NAME
preview_dir.mkdir(parents=True, exist_ok=True)
for f_name in ("test_roc_curves.png", "test_metrics_summary.json", "test_case_predictions.csv"):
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
