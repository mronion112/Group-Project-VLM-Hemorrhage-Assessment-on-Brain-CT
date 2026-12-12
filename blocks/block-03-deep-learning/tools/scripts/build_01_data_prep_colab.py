#!/usr/bin/env python3
"""Generate Notebook 01: Standalone BHSD Data Preprocessing & Shared Bundle Packaging."""

from __future__ import annotations

import csv
import json
from pathlib import Path

BLOCK3_DIR = Path(__file__).resolve().parents[2]
SPLITS_DIR = BLOCK3_DIR / "manifests" / "splits"
OUT_NB_PATH = BLOCK3_DIR / "notebooks" / "01_Block3_Data_Preprocessing.ipynb"


def load_splits(splits_dir: Path) -> dict[str, list[str]]:
    splits: dict[str, list[str]] = {}
    for split_name in ("train", "validation", "test"):
        csv_path = splits_dir / f"{split_name}.csv"
        with open(csv_path, encoding="utf-8") as f:
            splits[split_name] = [
                row["source_uri"].split("/")[-1].replace(".nii.gz", "")
                for row in csv.DictReader(f)
            ]
    return splits


def build_notebook(splits_dict: dict[str, list[str]]) -> dict:
    notebook: dict = {
        "cells": [],
        "metadata": {
            "accelerator": "CPU",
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
        """# 01 - BLOCK 3: XU LY DU LIEU DUNG CHUNG (CHAY 1 LAN DUY NHAT)

Notebook nay chi lam dung **1 nhiem vu duy nhat la chuan bi du lieu**:
1. Tai bo BHSD 192 ca (`label_192.zip`) va kiem tra du 192 anh CT + 192 mask dap an.
2. Chia tap co dinh theo benh nhan (`134 Train / 28 Validation / 30 Test`, 0% trung lap).
3. Cat **3 cua so CT** (`Brain`, `Subdural`, `Bone`) o do phan giai goc `512x512` va xuat dong thoi **ca 3 thu cho ca 2 bai toan**:
   - `npy/<case_id>_x.npy`: anh CT 3 kenh `uint8 (Z, 3, 512, 512)`
   - `npy/<case_id>_y.npy`: nhan phan loai `float32 (Z, 6)` (`[Any_ICH, EDH, SDH, SAH, IPH, IVH]`)
   - `npy/<case_id>_m.npy`: mat na to 5 mau `uint8 (Z, 512, 512)` (`0..5`)
   - `manifest.json`: thong tin metadata, `affine` 4x4 va `spacing` de khoi phuc 3D NIfTI
4. Dong goi thanh 1 file `.tar` khong nen **`bhsd_processed_512.tar`** luu vao **Google Drive** (tren Colab) hoac **`/kaggle/working/bhsd_processed_512.tar`** (tren Kaggle).

**Loi ich & Cach dung:**
- **Google Colab:** Chay notebook nay **1 lan duy nhat** (khong can GPU). Cac notebook `02 / 03 / 03b` se tu dong doc tu Google Drive.
- **Kaggle (khuyen nghi de tiet kiem GPU):** Bat `Settings -> Internet -> On`, chay xong bam **Save Version -> Save & Run All** (hoac Save Quick Version neu da co file trong `/kaggle/working`). Sang notebook `02 / 03 / 03b`, bam **Add Input** chon Output cua notebook 01 nay de dung chung ma khong can tai lai!"""
    )

    # Cell 2: Setup & Auto Env Detection (Kaggle / Colab)
    add_md(
        """## Buoc 1: Cai thu vien & Tu dong nhan dien moi truong (Kaggle / Colab)

Code tu dong phat hien neu dang chay tren **Kaggle** (`/kaggle/working` ton tai):
- File tam (`raw_bhsd`, `bhsd_cache`) duoc dat tai `/kaggle/tmp/` de khong chiem dung luong `/kaggle/working/` (gioi han 20 GB).
- File goi cuoi **`bhsd_processed_512.tar`** se duoc xuat thang ra `/kaggle/working/bhsd_processed_512.tar`.
- Tren **Google Colab**, neu `USE_GOOGLE_DRIVE = True`, file goi duoc luu vao `MyDrive/Block3_BHSD_Processed/`."""
    )
    add_code(
        """!pip install -q nibabel scipy tqdm matplotlib

import gc
import json
import os
import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np
from scipy.ndimage import zoom
from tqdm.auto import tqdm

USE_GOOGLE_DRIVE = True
IS_KAGGLE = Path("/kaggle/working").exists()

if IS_KAGGLE:
    CACHE_ROOT = Path("/kaggle/tmp/bhsd_cache")
    RAW_ROOT = Path("/kaggle/tmp/raw_bhsd")
    DRIVE_DATA_DIR = Path("/kaggle/working")
    ENV_NAME = "Kaggle"
else:
    CACHE_ROOT = Path("/content/bhsd_cache")
    RAW_ROOT = Path("/content/raw_bhsd")
    DRIVE_DATA_DIR = Path("/content/Block3_BHSD_Processed")
    ENV_NAME = "Colab/Local"
    if USE_GOOGLE_DRIVE:
        try:
            from google.colab import drive

            drive.mount("/content/drive")
            DRIVE_DATA_DIR = Path("/content/drive/MyDrive/Block3_BHSD_Processed")
        except Exception as exc:
            print(f"Khong the mount Google Drive ({exc}), dung thu muc cuc bo.")

NPY_DIR = CACHE_ROOT / "npy"
DRIVE_DATA_DIR.mkdir(parents=True, exist_ok=True)
BUNDLE_TAR = DRIVE_DATA_DIR / "bhsd_processed_512.tar"
print(f"Moi truong: {ENV_NAME} | RAW_ROOT={RAW_ROOT} | CACHE_ROOT={CACHE_ROOT}")
print(f"File goi dau ra: {BUNDLE_TAR}")
"""
    )

    # Cell 3: Download BHSD
    add_md(
        """## Buoc 2: Tai va giai nen du lieu goc BHSD (192 ca CT 3D)

Tai file `label_192.zip` tu Hugging Face vao `RAW_ROOT` va kiem tra du 192 file anh CT + 192 file dap an. *(Neu chay tren Kaggle, nho bat `Settings -> Internet -> On` truoc khi chay).*"""
    )
    add_code(
        """RAW_ROOT.mkdir(parents=True, exist_ok=True)
ZIP_PATH = RAW_ROOT / "label_192.zip"
EXTRACT_DIR = RAW_ROOT / "label_192"

if not EXTRACT_DIR.exists():
    if not ZIP_PATH.exists() or ZIP_PATH.stat().st_size < 10_000_000:
        print("Dang tai BHSD label_192.zip (khoang 1.35 GB)...")
        ret = subprocess.run(
            [
                "wget",
                "-q",
                "--show-progress",
                "-O",
                str(ZIP_PATH),
                "https://huggingface.co/datasets/WuBiao/BHSD/resolve/main/label_192.zip",
            ],
            check=False,
        )
        if ret.returncode != 0 or not ZIP_PATH.exists() or ZIP_PATH.stat().st_size < 10_000_000:
            raise RuntimeError(
                "Khong tai duoc label_192.zip! Neu dang dung Kaggle, hay bat Settings -> Internet -> On roi chay lai."
            )
    print("Dang giai nen...")
    subprocess.run(["unzip", "-q", "-o", str(ZIP_PATH), "-d", str(RAW_ROOT)], check=True)
    print("Giai nen xong!")
else:
    print("Da co san du lieu tai:", EXTRACT_DIR)

IMAGES_DIR = EXTRACT_DIR / "images"
GT_DIR = EXTRACT_DIR / "ground truths"
n_imgs = len(list(IMAGES_DIR.glob("*.nii.gz")))
n_gts = len(list(GT_DIR.glob("*.nii.gz")))
print(f"So file CT tim thay: {n_imgs} | So file Mask dap an tim thay: {n_gts}")
assert n_imgs == 192 and n_gts == 192, "So luong file BHSD khong du 192!"
"""
    )

    # Cell 4: Locked Splits
    add_md(
        """## Buoc 3: Khoa danh sach chia tap theo benh nhan (134 / 28 / 30)

Su dung danh sach chia tap chuan cua nhom (`patient_level_split`, 0% trung lap benh nhan giua Train, Validation va Test)."""
    )
    add_code(
        f"""SPLITS = {{
    "train": {json.dumps(splits_dict["train"])},
    "validation": {json.dumps(splits_dict["validation"])},
    "test": {json.dumps(splits_dict["test"])},
}}

train_set = set(SPLITS["train"])
val_set = set(SPLITS["validation"])
test_set = set(SPLITS["test"])
assert train_set.isdisjoint(val_set), "Ro ri du lieu giua train va validation!"
assert train_set.isdisjoint(test_set), "Ro ri du lieu giua train va test!"
assert val_set.isdisjoint(test_set), "Ro ri du lieu giua validation va test!"
assert len(train_set) == 134 and len(val_set) == 28 and len(test_set) == 30
print(f"Chia tap hop le (0% trung lap): Train={{len(train_set)}} | Val={{len(val_set)}} | Test={{len(test_set)}}")
"""
    )

    # Cell 5: Unified Preprocessing Loop
    add_md(
        """## Buoc 4: Tien xu ly thong nhat cho ca Classification va Segmentation 0..5

Voi moi ca benh:
- Cat 3 cua so CT (`Brain 40/80`, `Subdural 80/200`, `Bone 600/2800`) o dung `512x512` -> luu `<cid>_x.npy` (`uint8`).
- Quet tung lat mask `0..5` -> tao nhan phan loai `<cid>_y.npy` (`float32`, 6 cot `[Any_ICH, EDH, SDH, SAH, IPH, IVH]`).
- Bao toan mat na so nguyen `0..5` (dung `order=0` nearest neighbor neu can resize) -> luu `<cid>_m.npy` (`uint8`).
- Ghi day du `case_meta` (ca `affine` 4x4 va `spacing_xyz_mm` de Notebook 03 xuat file NIfTI 3D Slicer ma khong can doc lai file goc)."""
    )
    add_code(
        """CLS_LABEL_NAMES = ["Any_ICH", "EDH", "SDH", "SAH", "IPH", "IVH"]
# Ma voxel goc BHSD: 1=EDH, 2=IPH, 3=IVH, 4=SAH, 5=SDH -> vector phan loai [Any_ICH, EDH, SDH, SAH, IPH, IVH]
BHSD_TO_CANONICAL = {1: 1, 5: 2, 4: 3, 2: 4, 3: 5}
SEG_CLASS_NAMES = {
    "0": "Background",
    "1": "EDH",
    "2": "IPH",
    "3": "IVH",
    "4": "SAH",
    "5": "SDH",
}


def apply_window(hu: np.ndarray, level: float, width: float) -> np.ndarray:
    low = level - width / 2.0
    high = level + width / 2.0
    return np.clip((hu - low) / (high - low), 0.0, 1.0)


def hu_to_3window_uint8(hu_slice: np.ndarray) -> np.ndarray:
    w_brain = apply_window(hu_slice, 40.0, 80.0)
    w_sub = apply_window(hu_slice, 80.0, 200.0)
    w_bone = apply_window(hu_slice, 600.0, 2800.0)
    stacked = np.stack([w_brain, w_sub, w_bone], axis=0)
    return (stacked * 255.0).round().astype(np.uint8)


def process_unified_case(case_id: str, target_hw: tuple[int, int] = (512, 512)):
    img_path = IMAGES_DIR / f"{case_id}.nii.gz"
    gt_path = GT_DIR / f"{case_id}.nii.gz"

    img_nii = nib.load(str(img_path))
    gt_nii = nib.load(str(gt_path))
    spacing_xyz = [float(s) for s in img_nii.header.get_zooms()[:3]]
    orig_shape_xyz = [int(d) for d in gt_nii.shape[:3]]
    affine_4x4 = [[float(v) for v in row] for row in img_nii.affine.tolist()]

    img_data = np.asarray(img_nii.dataobj, dtype=np.float32)
    img_data = np.clip(img_data, -1024.0, 3071.0)
    img_zyx = np.transpose(img_data, (2, 1, 0))

    gt_data = np.asarray(gt_nii.dataobj, dtype=np.uint8)
    gt_zyx = np.clip(np.transpose(gt_data, (2, 1, 0)), 0, 5).astype(np.uint8)
    z_len = int(gt_zyx.shape[0])

    need_resize_x = img_zyx.shape[1:] != target_hw
    if need_resize_x:
        x_factors = (target_hw[0] / img_zyx.shape[1], target_hw[1] / img_zyx.shape[2])

    x_slices = []
    for z in range(z_len):
        hu_2d = img_zyx[z]
        if need_resize_x:
            hu_2d = zoom(hu_2d, x_factors, order=1)
        x_slices.append(hu_to_3window_uint8(hu_2d))
    x_zyx = np.stack(x_slices, axis=0)

    if gt_zyx.shape[1:] != target_hw:
        m_factors = (target_hw[0] / gt_zyx.shape[1], target_hw[1] / gt_zyx.shape[2])
        m_slices = [zoom(gt_zyx[z], m_factors, order=0).astype(np.uint8) for z in range(z_len)]
        m_zyx = np.clip(np.stack(m_slices, axis=0), 0, 5).astype(np.uint8)
    else:
        m_zyx = gt_zyx

    y_slices = []
    pos_slices = []
    brain_neg_slices = []
    slices_by_class = {str(c): [] for c in range(1, 6)}

    for z in range(z_len):
        y_vec = np.zeros(6, dtype=np.float32)
        u_vals = sorted(int(v) for v in set(np.unique(m_zyx[z]).tolist()) if 1 <= int(v) <= 5)
        if u_vals:
            y_vec[0] = 1.0
            pos_slices.append(int(z))
            for code in u_vals:
                slices_by_class[str(code)].append(int(z))
                if code in BHSD_TO_CANONICAL:
                    y_vec[BHSD_TO_CANONICAL[code]] = 1.0
        elif int(np.max(x_zyx[z, 0])) > 15:
            brain_neg_slices.append(int(z))
        y_slices.append(y_vec)

    y_zyx = np.stack(y_slices, axis=0)
    unique_vol_codes = sorted(int(c) for c in np.unique(m_zyx) if str(int(c)) in SEG_CLASS_NAMES and int(c) > 0)
    subtypes = [SEG_CLASS_NAMES[str(c)] for c in unique_vol_codes]

    meta = {
        "z_len": z_len,
        "pos_slices": pos_slices,
        "brain_neg_slices": brain_neg_slices,
        "slices_by_class": slices_by_class,
        "orig_shape_xyz": orig_shape_xyz,
        "spacing_xyz_mm": spacing_xyz,
        "voxel_vol_mm3": float(spacing_xyz[0] * spacing_xyz[1] * spacing_xyz[2]),
        "affine": affine_4x4,
        "subtypes": subtypes,
    }
    return x_zyx, y_zyx, m_zyx, meta


shutil.rmtree(CACHE_ROOT, ignore_errors=True)
NPY_DIR.mkdir(parents=True, exist_ok=True)

valid_cases = {"train": [], "validation": [], "test": []}
skipped_cases = []
case_meta = {}

for sp in ("train", "validation", "test"):
    print(f"Dang xu ly tap {sp} ({len(SPLITS[sp])} ca)...")
    for cid in tqdm(SPLITS[sp], desc=f"Prep {sp}"):
        try:
            x_zyx, y_zyx, m_zyx, meta = process_unified_case(cid, target_hw=(512, 512))
            np.save(NPY_DIR / f"{cid}_x.npy", x_zyx)
            np.save(NPY_DIR / f"{cid}_y.npy", y_zyx)
            np.save(NPY_DIR / f"{cid}_m.npy", m_zyx)
            valid_cases[sp].append(cid)
            case_meta[cid] = meta
            del x_zyx, y_zyx, m_zyx
            gc.collect()
        except Exception as exc:
            msg = f"{sp}/{cid}: {type(exc).__name__}: {exc}"
            skipped_cases.append(msg)
            print("BO QUA CA LOI:", msg)

manifest = {
    "schema_version": "1.0",
    "splits": SPLITS,
    "valid_cases": valid_cases,
    "skipped_cases": skipped_cases,
    "cls_label_names": CLS_LABEL_NAMES,
    "seg_class_names": SEG_CLASS_NAMES,
    "case_meta": case_meta,
}
MANIFEST_PATH = CACHE_ROOT / "manifest.json"
MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

print(
    f"Hoan tat xu ly: Train={len(valid_cases['train'])} | "
    f"Val={len(valid_cases['validation'])} | Test={len(valid_cases['test'])} | Loi={len(skipped_cases)}"
)
"""
    )

    # Cell 6: Visual & Statistical Sanity Check
    add_md(
        """## Buoc 5: Kiem tra thong ke va soi truoc 1 lat cat mau (3 cua so + 5 mau)

Xac nhan dung phan bo so lat duong tinh giua 3 tap va xem truoc hinh anh dau ra de chac chan khong co loi lech truc hay mat nhan truoc khi dong goi."""
    )
    add_code(
        """for sp in ("train", "validation", "test"):
    cids = valid_cases[sp]
    tot_z = sum(case_meta[c]["z_len"] for c in cids)
    tot_pos = sum(len(case_meta[c]["pos_slices"]) for c in cids)
    per_cls = {
        SEG_CLASS_NAMES[str(cls_id)]: sum(len(case_meta[c]["slices_by_class"][str(cls_id)]) for c in cids)
        for cls_id in range(1, 6)
    }
    print(f"[{sp:10s}] {len(cids):3d} ca | {tot_z:4d} lat | {tot_pos:4d} lat duong | theo loai: {per_cls}")

# Chon 1 ca Test co >= 2 the xuat huyet de ve kiem tra
sample_cid = next(
    (c for c in valid_cases["test"] if len(case_meta[c]["subtypes"]) >= 2),
    valid_cases["test"][0],
)
x_samp = np.load(NPY_DIR / f"{sample_cid}_x.npy", mmap_mode="r")
y_samp = np.load(NPY_DIR / f"{sample_cid}_y.npy")
m_samp = np.load(NPY_DIR / f"{sample_cid}_m.npy", mmap_mode="r")
best_z = int(np.argmax(np.sum(m_samp > 0, axis=(1, 2))))

COLOR_MAP = {
    1: np.array([1.0, 0.90, 0.0]),
    2: np.array([1.0, 0.15, 0.15]),
    3: np.array([0.0, 0.90, 1.0]),
    4: np.array([0.15, 0.95, 0.15]),
    5: np.array([0.95, 0.20, 0.95]),
}
brain_gray = x_samp[best_z, 0].astype(np.float32) / 255.0
overlay = np.stack([brain_gray, brain_gray, brain_gray], axis=-1)
for cls_id, col in COLOR_MAP.items():
    msk = m_samp[best_z] == cls_id
    if np.any(msk):
        overlay[msk] = 0.35 * overlay[msk] + 0.65 * col

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
titles = ["Brain Window (40/80)", "Subdural Window (80/200)", "Bone Window (600/2800)", f"Mask 0..5 ({case_meta[sample_cid]['subtypes']})"]
for i in range(3):
    axes[i].imshow(x_samp[best_z, i], cmap="gray", vmin=0, vmax=255)
    axes[i].set_title(titles[i], fontsize=10)
    axes[i].axis("off")
axes[3].imshow(np.clip(overlay, 0.0, 1.0))
axes[3].set_title(titles[3], fontsize=10)
axes[3].axis("off")

legend_patches = [Patch(facecolor=COLOR_MAP[c], label=f"{c}: {SEG_CLASS_NAMES[str(c)]}") for c in range(1, 6)]
fig.legend(handles=legend_patches, loc="lower center", ncol=5, fontsize=9)
plt.suptitle(f"Kiem tra mau {sample_cid} (z={best_z}) | vector y={y_samp[best_z].astype(int).tolist()}", fontsize=11)
plt.tight_layout(rect=[0, 0.06, 1, 0.95])
plt.show()
"""
    )

    # Cell 7: Package uncompressed .tar to Drive or /kaggle/working
    add_md(
        """## Buoc 6: Dong goi thanh `bhsd_processed_512.tar` luu vao Google Drive hoac `/kaggle/working`

Ta dung dinh dang **`.tar` khong nen** (khong gzip) de khi sang **Notebook 02 (Classification)**, **Notebook 03 (2D/2.5D Segmentation)** va **Notebook 03b (3D Segmentation)** chi mat vai chuc giay xa ra o cuc bo, khong ton CPU giai nen."""
    )
    add_code(
        """if IS_KAGGLE:
    if BUNDLE_TAR.exists():
        BUNDLE_TAR.unlink()
    print(f"Dang dong goi {CACHE_ROOT} -> {BUNDLE_TAR} ...")
    subprocess.run(["tar", "-cf", str(BUNDLE_TAR), "-C", str(CACHE_ROOT), "manifest.json", "npy"], check=True)
else:
    TMP_TAR = Path("/content/bhsd_processed_512.tar")
    if TMP_TAR.exists():
        TMP_TAR.unlink()
    print(f"Dang dong goi {CACHE_ROOT} -> {TMP_TAR} ...")
    subprocess.run(["tar", "-cf", str(TMP_TAR), "-C", str(CACHE_ROOT), "manifest.json", "npy"], check=True)
    if BUNDLE_TAR != TMP_TAR:
        print("Dang copy sang Google Drive:", BUNDLE_TAR)
        shutil.copy2(TMP_TAR, BUNDLE_TAR)

size_gb = round(BUNDLE_TAR.stat().st_size / (1024 ** 3), 2)
print("=" * 72)
print(f"HOAN TAT CHUAN BI DU LIEU! File goi: {BUNDLE_TAR} ({size_gb} GB)")
if IS_KAGGLE:
    print("BUOC TIEP THEO TREN KAGGLE:")
    print("  1) Bam Save Version -> Save & Run All (hoac Quick Save neu giu output).")
    print("  2) Mo Notebook 02 / 03 / 03b -> Add Input -> chon Notebook 01 nay de gan bhsd_processed_512.tar!")
else:
    print("Tu gio ban co the mo Notebook 02, 03 hoac 03b tren bat ky GPU nao va train ngay lap tuc!")
print("=" * 72)
"""
    )

    return notebook


def main() -> int:
    splits = load_splits(SPLITS_DIR)
    nb = build_notebook(splits)
    OUT_NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_NB_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)
    print(f"Generated {OUT_NB_PATH} with {len(nb['cells'])} cells.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
