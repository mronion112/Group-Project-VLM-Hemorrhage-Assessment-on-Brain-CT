"""Build anti-leakage Tier-1 Train (434) and NB Val (80) cohorts harmonized to LAS."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import io
import json
import pathlib
import random
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
from tqdm.auto import tqdm

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from remote_zip import Fetch, HttpRangeFile, http_fetch, http_size  # noqa: E402

BLOCK3_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = BLOCK3_ROOT / "manifests" / "splits"
CLEAN2_SRC_DIR = BLOCK3_ROOT / "data_raw" / "MBH_Train_2025_voxel-label"
BHSD_RAW_DIR = BLOCK3_ROOT / ".data_raw" / "raw_bhsd" / "label_192"
MBH_VAL_ZIP_URL = "https://huggingface.co/datasets/mbhseg/mbhseg25/resolve/valset/MBH_Val_2025_voxel-label.zip"
MBH_CASE_ZIP_URL = "https://huggingface.co/datasets/mbhseg/mbhseg25/resolve/main/MBH_Train_2025_case-label.zip"

SUBTYPE_NAMES: tuple[str, ...] = ("EDH", "SDH", "SAH", "IPH", "IVH")
SEG_CODE_TO_SUBTYPE: dict[int, str] = {1: "EDH", 2: "IPH", 3: "IVH", 4: "SAH", 5: "SDH"}
_LOCAL_HEADER = struct.Struct("<IHHHHHIIIHH")
SEED = 2026


def extract_patient_id(stem: str) -> str:
    """Extract canonical patient ID prefix 'ID_<patient>' from 'ID_<patient>_ID_<study>'."""
    clean = stem.replace(".nii.gz", "").split("/")[-1]
    parts = clean.split("_")
    if len(parts) < 4 or parts[0] != "ID" or parts[2] != "ID":
        raise ValueError(f"Unexpected case stem format '{stem}'; expected ID_<p>_ID_<s>")
    return f"{parts[0]}_{parts[1]}"


def reorient_nifti_to_las(nii: nib.Nifti1Image) -> nib.Nifti1Image:
    """Reorient a 3D NIfTI image cleanly to canonical LAS orientation."""
    src_ornt = nib.io_orientation(nii.affine)
    dst_ornt = nib.orientations.axcodes2ornt(("L", "A", "S"))
    if np.array_equal(src_ornt, dst_ornt):
        return nii
    xfm = nib.orientations.ornt_transform(src_ornt, dst_ornt)
    out = nii.as_reoriented(xfm)
    ax = "".join(nib.aff2axcodes(out.affine))
    if ax != "LAS":
        raise RuntimeError(f"Expected LAS orientation after reorient, got {ax}")
    return out


def consensus_multirater_3way(lbl1: np.ndarray, lbl3: np.ndarray, lbl5: np.ndarray) -> np.ndarray:
    """Voxel-wise 3-way majority vote across annotators (1, 3, 5), breaking 3-way ties to annot_3."""
    if lbl1.shape != lbl3.shape or lbl3.shape != lbl5.shape:
        raise ValueError(f"Shape mismatch across raters: {lbl1.shape}, {lbl3.shape}, {lbl5.shape}")
    # Whenever annot_1 and annot_5 agree, that value holds at least 2/3 majority; otherwise annot_3 wins or breaks ties.
    out = np.where(lbl1 == lbl5, lbl1, lbl3)
    return np.clip(out, 0, 5).astype(np.uint8)


def verify_zero_patient_overlap(groups: dict[str, set[str]]) -> None:
    """Assert pairwise disjointness of patient_id sets across cohort groups."""
    names = sorted(groups.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            inter = groups[a] & groups[b]
            if inter:
                sample = sorted(inter)[:5]
                raise ValueError(f"Patient overlap detected between '{a}' and '{b}': {len(inter)} IDs ({sample})")


def fetch_zip_member_any_compression(
    fetch: Fetch,
    info: zipfile.ZipInfo,
    max_retries: int = 4,
    zip_size: int | None = None,
) -> bytes:
    """Fetch a single ZIP member via HTTP Range supporting ZIP_STORED and ZIP_DEFLATED."""
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError(f"Unsupported ZIP compress_type={info.compress_type} for {info.filename}")

    name_len = len(info.filename.encode("utf-8"))
    # Extra fields in ZIP64 local headers can exceed 32 bytes, so read extra slack up front.
    initial_end = info.header_offset + _LOCAL_HEADER.size + name_len + 256 + info.compress_size - 1
    if zip_size is not None:
        initial_end = min(initial_end, zip_size - 1)

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            blob = fetch(info.header_offset, initial_end)
            if len(blob) < _LOCAL_HEADER.size:
                raise IOError(f"Truncated local header for {info.filename}: {len(blob)} bytes")
            fields = _LOCAL_HEADER.unpack(blob[: _LOCAL_HEADER.size])
            if fields[0] != 0x04034B50:
                raise ValueError(f"Bad local header signature for {info.filename}: {hex(fields[0])}")
            data_start = _LOCAL_HEADER.size + fields[9] + fields[10]
            needed = data_start + info.compress_size
            if len(blob) < needed:
                rem_end = info.header_offset + needed - 1
                if zip_size is not None:
                    rem_end = min(rem_end, zip_size - 1)
                blob += fetch(info.header_offset + len(blob), rem_end)
            payload = blob[data_start:needed]
            if len(payload) != info.compress_size:
                raise IOError(
                    f"Short read for {info.filename}: got {len(payload)}, expected {info.compress_size}"
                )
            if info.compress_type == zipfile.ZIP_STORED:
                return payload
            import zlib

            inflater = zlib.decompressobj(-15)
            out = inflater.decompress(payload) + inflater.flush()
            return out
        except (urllib.error.URLError, TimeoutError, IOError) as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(1.5 * (2**attempt))
    raise RuntimeError(f"Failed fetching {info.filename} after {max_retries} attempts: {last_exc}")


def verify_hu_array_sanity(arr: np.ndarray, source_name: str) -> None:
    """Check finite CT HU values and guard against double -1024 offset."""
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{source_name}: non-finite values in HU array")
    p1, p99 = [float(x) for x in np.percentile(arr, [1, 99])]
    if p1 < -1500.0 and p99 < 100.0:
        raise ValueError(f"{source_name}: suspicious double -1024 HU shift (p1={p1:.1f}, p99={p99:.1f})")
    if p99 > 20000.0:
        raise ValueError(f"{source_name}: excessive HU p99={p99:.1f}")


def _save_nifti_las_atomic(arr_or_nii: nib.Nifti1Image, out_path: Path, dtype=None) -> tuple[list[int], list[float], str]:
    """Save LAS NIfTI atomically via temporary file rename and return shape, zooms, axcodes."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if dtype is not None:
        data = np.asarray(arr_or_nii.dataobj, dtype=dtype)
        nii_to_save = nib.Nifti1Image(data, arr_or_nii.affine)
        nii_to_save.header.set_zooms(arr_or_nii.header.get_zooms()[:3])
    else:
        nii_to_save = arr_or_nii

    tmp_path = out_path.with_name(f".tmp_{out_path.name}")
    nib.save(nii_to_save, str(tmp_path))
    tmp_path.replace(out_path)
    shape = [int(d) for d in nii_to_save.shape[:3]]
    zooms = [round(float(z), 6) for z in nii_to_save.header.get_zooms()[:3]]
    ax = "".join(nib.aff2axcodes(nii_to_save.affine))
    return shape, zooms, ax


def _mask_subtype_flags(mask_arr: np.ndarray) -> dict[str, int]:
    uniq = set(int(v) for v in np.unique(mask_arr) if 1 <= int(v) <= 5)
    present = {SEG_CODE_TO_SUBTYPE[c] for c in uniq}
    return {s: int(s in present) for s in SUBTYPE_NAMES}


def _compute_3d_dice(a: np.ndarray, b: np.ndarray) -> float:
    pa = a > 0
    pb = b > 0
    s_a, s_b = int(np.count_nonzero(pa)), int(np.count_nonzero(pb))
    if s_a == 0 and s_b == 0:
        return 1.0
    if s_a == 0 or s_b == 0:
        return 0.0
    return float(2.0 * np.count_nonzero(pa & pb) / (s_a + s_b))


def build_dedup_plans(
    bhsd_splits_dir: Path,
    clean2_dir: Path,
    mbh_val_stems: list[str],
    mbh_case_stems: list[str],
    mbh_case_diseased: dict[str, dict],
    n_nb_val: int = 80,
    n_nb_train: int = 250,
    seed: int = SEED,
) -> tuple[dict, list[dict], list[dict]]:
    """Run exhaustive patient-level anti-leakage deduplication and assign NB Val / Train cohorts."""
    bhsd_rows: dict[str, list[dict]] = {}
    bhsd_pids: dict[str, set[str]] = {}
    all_bhsd_stems: set[str] = set()
    for sp in ("train", "validation", "test"):
        with (bhsd_splits_dir / f"{sp}.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        bhsd_rows[sp] = rows
        bhsd_pids[sp] = set()
        for r in rows:
            stem = r["source_uri"].split("/")[-1].replace(".nii.gz", "")
            r["stem"] = stem
            r["patient_id"] = extract_patient_id(stem)
            bhsd_pids[sp].add(r["patient_id"])
            all_bhsd_stems.add(stem)

    clean2_stems = sorted(p.name for p in clean2_dir.iterdir() if p.is_dir() and p.name not in all_bhsd_stems)
    clean2_pids = {extract_patient_id(s) for s in clean2_stems}
    mbh_val_pids = {extract_patient_id(s) for s in mbh_val_stems}

    protected_by_group = {
        "bhsd_train": bhsd_pids["train"],
        "bhsd_val": bhsd_pids["validation"],
        "bhsd_test": bhsd_pids["test"],
        "clean2": clean2_pids,
        "mbh_val48": mbh_val_pids,
    }
    all_protected_pids = set().union(*protected_by_group.values())

    diseased_raw = [s for s in mbh_case_stems if s in mbh_case_diseased]
    normal_raw = [s for s in mbh_case_stems if s not in mbh_case_diseased]

    excluded_diseased: dict[str, list[str]] = {k: [] for k in protected_by_group}
    clean_diseased_stems: list[str] = []
    clean_diseased_pids: set[str] = set()
    for s in diseased_raw:
        pid = extract_patient_id(s)
        matched = False
        for gname, gset in protected_by_group.items():
            if pid in gset:
                excluded_diseased[gname].append(s)
                matched = True
        if not matched:
            clean_diseased_stems.append(s)
            clean_diseased_pids.add(pid)

    excluded_normal: dict[str, list[str]] = {k: [] for k in protected_by_group}
    excluded_normal_shared_with_diseased: list[str] = []
    # Map pure normal patient_id -> sorted list of scan stems (choose first alphabetically for 1 scan/patient).
    pure_normal_by_pid: dict[str, list[str]] = {}
    for s in sorted(normal_raw):
        pid = extract_patient_id(s)
        matched = False
        for gname, gset in protected_by_group.items():
            if pid in gset:
                excluded_normal[gname].append(s)
                matched = True
        if matched:
            continue
        if pid in clean_diseased_pids:
            excluded_normal_shared_with_diseased.append(s)
            continue
        pure_normal_by_pid.setdefault(pid, []).append(s)

    pure_pids_sorted = sorted(pure_normal_by_pid.keys())
    if len(pure_pids_sorted) < n_nb_val + n_nb_train:
        raise ValueError(
            f"Not enough pure normal patients ({len(pure_pids_sorted)}) for {n_nb_val}+{n_nb_train}"
        )

    rng = random.Random(seed)
    shuffled_pids = list(pure_pids_sorted)
    rng.shuffle(shuffled_pids)
    nb_val_pids_list = sorted(shuffled_pids[:n_nb_val])
    nb_train_pids_list = sorted(shuffled_pids[n_nb_val : n_nb_val + n_nb_train])

    nb_val_stems = [pure_normal_by_pid[pid][0] for pid in nb_val_pids_list]
    nb_train_stems = [pure_normal_by_pid[pid][0] for pid in nb_train_pids_list]

    verify_zero_patient_overlap(
        {
            "bhsd_train": bhsd_pids["train"],
            "bhsd_val": bhsd_pids["validation"],
            "bhsd_test": bhsd_pids["test"],
            "clean2": clean2_pids,
            "mbh_val48": mbh_val_pids,
            "nb_val": set(nb_val_pids_list),
            "nb_train": set(nb_train_pids_list),
        }
    )
    # Also ensure selected normal cohorts are disjoint from MBH_case clean diseased patients.
    if (set(nb_val_pids_list) | set(nb_train_pids_list)) & clean_diseased_pids:
        raise ValueError("Selected normal patients intersect clean diseased patients!")

    audit = {
        "seed": seed,
        "overlap_verified_zero": True,
        "bhsd_counts": {k: len(v) for k, v in bhsd_rows.items()},
        "bhsd_patient_counts": {k: len(v) for k, v in bhsd_pids.items()},
        "clean2_stems": clean2_stems,
        "mbh_val48_count": len(mbh_val_stems),
        "mbh_case_raw": {
            "total": len(mbh_case_stems),
            "diseased": len(diseased_raw),
            "normal": len(normal_raw),
        },
        "mbh_case_exclusions": {
            "diseased_excluded_by_protected_group": {k: v for k, v in excluded_diseased.items() if v},
            "normal_excluded_by_protected_group": {k: v for k, v in excluded_normal.items() if v},
            "normal_excluded_shared_with_case_diseased": sorted(excluded_normal_shared_with_diseased),
        },
        "mbh_case_clean_pools": {
            "clean_diseased_scans": len(clean_diseased_stems),
            "clean_diseased_unique_patients": len(clean_diseased_pids),
            "pure_normal_unique_patients": len(pure_pids_sorted),
            "selected_nb_val_count": len(nb_val_stems),
            "selected_nb_train_count": len(nb_train_stems),
        },
    }

    nb_val_records = [
        {
            "case_id": s,
            "patient_id": extract_patient_id(s),
            "source_dataset": "mbh_case_normal",
            "is_normal": 1,
            "has_voxel_mask": 0,
            "EDH": 0,
            "SDH": 0,
            "SAH": 0,
            "IPH": 0,
            "IVH": 0,
            "rel_image_path": f".data_raw/tier1_las/nb_val80/{s}.nii.gz",
            "rel_mask_path": "",
        }
        for s in sorted(nb_val_stems)
    ]

    # Tier-1 train plan entries; subtype flags for mbh_val48 & clean2 get filled after mask consensus.
    tier1_train_records: list[dict] = []
    for r in sorted(bhsd_rows["train"], key=lambda x: x["stem"]):
        s = r["stem"]
        tier1_train_records.append(
            {
                "case_id": s,
                "patient_id": r["patient_id"],
                "source_dataset": "bhsd_train",
                "is_normal": 0,
                "has_voxel_mask": 1,
                **{sub: int(r[sub]) for sub in SUBTYPE_NAMES},
                "rel_image_path": f".data_raw/raw_bhsd/label_192/images/{s}.nii.gz",
                "rel_mask_path": f".data_raw/raw_bhsd/label_192/ground truths/{s}.nii.gz",
            }
        )
    for s in sorted(mbh_val_stems):
        tier1_train_records.append(
            {
                "case_id": s,
                "patient_id": extract_patient_id(s),
                "source_dataset": "mbh_val48",
                "is_normal": 0,
                "has_voxel_mask": 1,
                **{sub: 0 for sub in SUBTYPE_NAMES},
                "rel_image_path": f".data_raw/tier1_las/mbh_val48/{s}/image.nii.gz",
                "rel_mask_path": f".data_raw/tier1_las/mbh_val48/{s}/mask.nii.gz",
            }
        )
    for s in sorted(clean2_stems):
        tier1_train_records.append(
            {
                "case_id": s,
                "patient_id": extract_patient_id(s),
                "source_dataset": "mbh_train_clean2",
                "is_normal": 0,
                "has_voxel_mask": 1,
                **{sub: 0 for sub in SUBTYPE_NAMES},
                "rel_image_path": f".data_raw/tier1_las/clean2/{s}/image.nii.gz",
                "rel_mask_path": f".data_raw/tier1_las/clean2/{s}/mask.nii.gz",
            }
        )
    for s in sorted(nb_train_stems):
        tier1_train_records.append(
            {
                "case_id": s,
                "patient_id": extract_patient_id(s),
                "source_dataset": "mbh_case_normal",
                "is_normal": 1,
                "has_voxel_mask": 0,
                "EDH": 0,
                "SDH": 0,
                "SAH": 0,
                "IPH": 0,
                "IVH": 0,
                "rel_image_path": f".data_raw/tier1_las/nb_train250/{s}.nii.gz",
                "rel_mask_path": "",
            }
        )

    return audit, nb_val_records, tier1_train_records


def write_manifest_csv(path: Path, records: list[dict]) -> None:
    fieldnames = [
        "case_id",
        "patient_id",
        "source_dataset",
        "is_normal",
        "has_voxel_mask",
        *SUBTYPE_NAMES,
        "rel_image_path",
        "rel_mask_path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def _harmonize_mbh_val_48(raw_zip_path: Path, out_dir: Path) -> tuple[dict[str, dict], dict]:
    """Download/extract MBH_Val_2025_voxel-label.zip and save LAS + 3-rater consensus masks."""
    raw_zip_path.parent.mkdir(parents=True, exist_ok=True)
    expected_size = http_size(MBH_VAL_ZIP_URL, timeout=60)
    if not raw_zip_path.exists() or raw_zip_path.stat().st_size != expected_size:
        print(f"Downloading MBH_Val_2025_voxel-label.zip ({expected_size / 1e6:.1f} MB)...")
        subprocess.run(
            ["curl", "-L", "-C", "-", "-sS", "-o", str(raw_zip_path), MBH_VAL_ZIP_URL],
            check=True,
        )
        if raw_zip_path.stat().st_size != expected_size:
            raise RuntimeError(
                f"MBH_Val zip size mismatch: got {raw_zip_path.stat().st_size}, expected {expected_size}"
            )

    subtype_flags_by_case: dict[str, dict] = {}
    rater_dices = {"annot_1": [], "annot_3": [], "annot_5": []}
    ax_counts: dict[str, int] = {}
    shapes: dict[str, int] = {}
    non512: list[dict] = []

    with zipfile.ZipFile(raw_zip_path, "r") as zf:
        stems = sorted({n.split("/")[0] for n in zf.namelist() if n.endswith("/image.nii.gz")})
        for stem in tqdm(stems, desc="Harmonize MBH_Val48"):
            case_out = out_dir / stem
            img_out = case_out / "image.nii.gz"
            msk_out = case_out / "mask.nii.gz"
            if img_out.exists() and msk_out.exists():
                m_nii = nib.load(str(msk_out))
                i_nii = nib.load(str(img_out))
                ax = "".join(nib.aff2axcodes(i_nii.affine))
                ax_counts[ax] = ax_counts.get(ax, 0) + 1
                sh = f"{i_nii.shape[0]}x{i_nii.shape[1]}"
                shapes[sh] = shapes.get(sh, 0) + 1
                if i_nii.shape[:2] != (512, 512):
                    non512.append({"case_id": stem, "shape": list(i_nii.shape)})
                subtype_flags_by_case[stem] = _mask_subtype_flags(np.asarray(m_nii.dataobj, dtype=np.uint8))
                continue

            img_nii = reorient_nifti_to_las(nib.Nifti1Image.from_bytes(gzip.decompress(zf.read(f"{stem}/image.nii.gz"))))
            a1 = reorient_nifti_to_las(nib.Nifti1Image.from_bytes(gzip.decompress(zf.read(f"{stem}/label_annot_1.nii.gz"))))
            a3 = reorient_nifti_to_las(nib.Nifti1Image.from_bytes(gzip.decompress(zf.read(f"{stem}/label_annot_3.nii.gz"))))
            a5 = reorient_nifti_to_las(nib.Nifti1Image.from_bytes(gzip.decompress(zf.read(f"{stem}/label_annot_5.nii.gz"))))

            arr_img = np.asarray(img_nii.dataobj, dtype=np.float32)
            verify_hu_array_sanity(arr_img, f"MBH_Val48:{stem}")

            l1 = np.asarray(a1.dataobj, dtype=np.uint8)
            l3 = np.asarray(a3.dataobj, dtype=np.uint8)
            l5 = np.asarray(a5.dataobj, dtype=np.uint8)
            if not (arr_img.shape == l1.shape == l3.shape == l5.shape):
                raise ValueError(f"MBH_Val48 {stem} shape mismatch: img={arr_img.shape}, a1={l1.shape}, a3={l3.shape}, a5={l5.shape}")
            cons = consensus_multirater_3way(l1, l3, l5)
            rater_dices["annot_1"].append(_compute_3d_dice(l1, cons))
            rater_dices["annot_3"].append(_compute_3d_dice(l3, cons))
            rater_dices["annot_5"].append(_compute_3d_dice(l5, cons))

            cons_nii = nib.Nifti1Image(cons, img_nii.affine)
            cons_nii.header.set_zooms(img_nii.header.get_zooms()[:3])
            shape, _, ax = _save_nifti_las_atomic(img_nii, img_out)
            _save_nifti_las_atomic(cons_nii, msk_out, dtype=np.uint8)

            ax_counts[ax] = ax_counts.get(ax, 0) + 1
            sh = f"{shape[0]}x{shape[1]}"
            shapes[sh] = shapes.get(sh, 0) + 1
            if tuple(shape[:2]) != (512, 512):
                non512.append({"case_id": stem, "shape": shape})
            subtype_flags_by_case[stem] = _mask_subtype_flags(cons)

    qc = {
        "count": len(subtype_flags_by_case),
        "axcodes": ax_counts,
        "inplane_shapes": shapes,
        "non_512_cases": non512,
        "rater_vs_consensus_whole_dice_mean": {
            k: round(float(np.mean(v)), 4) if v else None for k, v in rater_dices.items()
        },
        "subtype_case_counts": {s: sum(v[s] for v in subtype_flags_by_case.values()) for s in SUBTYPE_NAMES},
    }
    return subtype_flags_by_case, qc


def _harmonize_clean2(clean2_stems: list[str], out_dir: Path) -> tuple[dict[str, dict], dict]:
    """Read-only copy & LAS reorient clean2 cases from data_raw using annot_3."""
    flags_by_case: dict[str, dict] = {}
    ax_counts: dict[str, int] = {}
    for stem in clean2_stems:
        src = CLEAN2_SRC_DIR / stem
        img_nii = reorient_nifti_to_las(nib.load(str(src / "image.nii.gz")))
        lbl_nii = reorient_nifti_to_las(nib.load(str(src / "label_annot_3.nii.gz")))
        arr = np.asarray(img_nii.dataobj, dtype=np.float32)
        verify_hu_array_sanity(arr, f"Clean2:{stem}")
        lbl_arr = np.clip(np.asarray(lbl_nii.dataobj, dtype=np.uint8), 0, 5).astype(np.uint8)
        cons_nii = nib.Nifti1Image(lbl_arr, img_nii.affine)
        cons_nii.header.set_zooms(img_nii.header.get_zooms()[:3])

        case_out = out_dir / stem
        _, _, ax = _save_nifti_las_atomic(img_nii, case_out / "image.nii.gz")
        _save_nifti_las_atomic(cons_nii, case_out / "mask.nii.gz", dtype=np.uint8)
        ax_counts[ax] = ax_counts.get(ax, 0) + 1
        flags_by_case[stem] = _mask_subtype_flags(lbl_arr)

    return flags_by_case, {
        "count": len(flags_by_case),
        "axcodes": ax_counts,
        "subtype_case_counts": {s: sum(v[s] for v in flags_by_case.values()) for s in SUBTYPE_NAMES},
    }


def _stream_normal_cohort(
    zip_infos_by_name: dict[str, zipfile.ZipInfo],
    stems: list[str],
    out_dir: Path,
    tag: str,
    zip_size: int | None = None,
    max_workers: int = 4,
) -> dict:
    """Stream selected normal NIfTI scans via HTTP Range, reorient to LAS, and save atomically."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fetch_fn = http_fetch(MBH_CASE_ZIP_URL, timeout=120)

    def _process_one(stem: str) -> tuple[str, list[int], list[float], str]:
        out_path = out_dir / f"{stem}.nii.gz"
        if out_path.exists() and out_path.stat().st_size > 10_000:
            nii = nib.load(str(out_path))
            ax = "".join(nib.aff2axcodes(nii.affine))
            if ax == "LAS":
                return stem, [int(d) for d in nii.shape[:3]], [round(float(z), 6) for z in nii.header.get_zooms()[:3]], ax

        info = zip_infos_by_name[f"{stem}.nii.gz"]
        gz_bytes = fetch_zip_member_any_compression(fetch_fn, info, zip_size=zip_size)
        nii = reorient_nifti_to_las(nib.Nifti1Image.from_bytes(gzip.decompress(gz_bytes)))
        arr = np.asarray(nii.dataobj, dtype=np.float32)
        verify_hu_array_sanity(arr, f"{tag}:{stem}")
        sh, zm, ax = _save_nifti_las_atomic(nii, out_path)
        return stem, sh, zm, ax

    ax_counts: dict[str, int] = {}
    shapes: dict[str, int] = {}
    non512: list[dict] = []
    dz_vals: list[float] = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_process_one, s): s for s in stems}
        for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Stream {tag}"):
            stem, sh, zm, ax = fut.result()
            ax_counts[ax] = ax_counts.get(ax, 0) + 1
            k_sh = f"{sh[0]}x{sh[1]}"
            shapes[k_sh] = shapes.get(k_sh, 0) + 1
            if tuple(sh[:2]) != (512, 512):
                non512.append({"case_id": stem, "shape": sh})
            dz_vals.append(zm[2])

    return {
        "count": len(stems),
        "axcodes": ax_counts,
        "inplane_shapes": shapes,
        "non_512_cases": non512,
        "dz_mm_min_median_max": [round(float(min(dz_vals)), 3), round(float(np.median(dz_vals)), 3), round(float(max(dz_vals)), 3)],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare anti-leakage Tier-1 Train and NB Val cohorts.")
    parser.add_argument("--skip-download", action="store_true", help="Write dedup manifests only without downloading NIfTIs.")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    print("Reading remote MBH_Val_2025 & MBH_Train_2025_case-label central directories...")
    val_rf = HttpRangeFile(http_fetch(MBH_VAL_ZIP_URL, timeout=60), http_size(MBH_VAL_ZIP_URL))
    with zipfile.ZipFile(val_rf) as vzf:
        mbh_val_stems = sorted({n.split("/")[0] for n in vzf.namelist() if n.endswith("/image.nii.gz")})

    case_zip_size = http_size(MBH_CASE_ZIP_URL)
    case_rf = HttpRangeFile(http_fetch(MBH_CASE_ZIP_URL, timeout=60), case_zip_size)
    with zipfile.ZipFile(case_rf) as czf:
        case_infos = {info.filename: info for info in czf.infolist() if info.filename.endswith(".nii.gz")}
        mbh_case_stems = sorted(k.replace(".nii.gz", "") for k in case_infos)
        csv_rows = list(csv.DictReader(io.StringIO(czf.read("case-wise_annotation.csv").decode("utf-8"))))
    mbh_case_diseased = {r["patientID_studyID"]: r for r in csv_rows}

    audit, nb_val_recs, tier1_train_recs = build_dedup_plans(
        bhsd_splits_dir=SPLITS_DIR,
        clean2_dir=CLEAN2_SRC_DIR,
        mbh_val_stems=mbh_val_stems,
        mbh_case_stems=mbh_case_stems,
        mbh_case_diseased=mbh_case_diseased,
        n_nb_val=80,
        n_nb_train=250,
        seed=SEED,
    )

    if not args.skip_download:
        tier1_root = BLOCK3_ROOT / ".data_raw" / "tier1_las"
        val48_flags, val48_qc = _harmonize_mbh_val_48(
            BLOCK3_ROOT / ".data_raw" / "raw_mbh_val" / "MBH_Val_2025_voxel-label.zip",
            tier1_root / "mbh_val48",
        )
        clean2_flags, clean2_qc = _harmonize_clean2(audit["clean2_stems"], tier1_root / "clean2")

        for r in tier1_train_recs:
            cid = r["case_id"]
            if cid in val48_flags:
                r.update(val48_flags[cid])
            elif cid in clean2_flags:
                r.update(clean2_flags[cid])

        nb_val_qc = _stream_normal_cohort(
            case_infos,
            [r["case_id"] for r in nb_val_recs],
            tier1_root / "nb_val80",
            "NB_Val80",
            zip_size=case_zip_size,
            max_workers=args.workers,
        )
        nb_train_stems = [r["case_id"] for r in tier1_train_recs if r["source_dataset"] == "mbh_case_normal"]
        nb_train_qc = _stream_normal_cohort(
            case_infos,
            nb_train_stems,
            tier1_root / "nb_train250",
            "NB_Train250",
            zip_size=case_zip_size,
            max_workers=args.workers,
        )

        # Compute BHSD Train + Tier-1 Diseased Train subtype comparison.
        bhsd_train_sub = {s: sum(r[s] for r in tier1_train_recs if r["source_dataset"] == "bhsd_train") for s in SUBTYPE_NAMES}
        tier1_dis_sub = {s: sum(r[s] for r in tier1_train_recs if r["is_normal"] == 0) for s in SUBTYPE_NAMES}
        qc_summary = {
            "total_tier1_train": len(tier1_train_recs),
            "total_tier1_diseased": sum(1 for r in tier1_train_recs if r["is_normal"] == 0),
            "total_tier1_normal": sum(1 for r in tier1_train_recs if r["is_normal"] == 1),
            "total_nb_val": len(nb_val_recs),
            "bhsd_train_subtype_counts": bhsd_train_sub,
            "tier1_diseased_train_subtype_counts": tier1_dis_sub,
            "mbh_val48_qc": val48_qc,
            "clean2_qc": clean2_qc,
            "nb_val80_qc": nb_val_qc,
            "nb_train250_qc": nb_train_qc,
        }
        (SPLITS_DIR / "tier1_qc_summary.json").write_text(json.dumps(qc_summary, indent=2) + "\n", encoding="utf-8")
        print("Wrote tier1_qc_summary.json:", json.dumps({k: v for k, v in qc_summary.items() if not k.endswith("_qc")}, indent=2))

    (SPLITS_DIR / "mbh_case_dedup_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    write_manifest_csv(SPLITS_DIR / "nb_val_manifest.csv", nb_val_recs)
    write_manifest_csv(SPLITS_DIR / "tier1_train_manifest.csv", tier1_train_recs)
    print(f"Wrote dedup audit, nb_val_manifest.csv ({len(nb_val_recs)}), tier1_train_manifest.csv ({len(tier1_train_recs)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
