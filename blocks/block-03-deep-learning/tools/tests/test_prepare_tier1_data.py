"""Unit tests for tools/src/prepare_tier1_data.py."""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from prepare_tier1_data import (  # noqa: E402
    consensus_multirater_3way,
    extract_patient_id,
    fetch_zip_member_any_compression,
    reorient_nifti_to_las,
    verify_zero_patient_overlap,
)


def test_extract_patient_id():
    assert extract_patient_id("ID_3be7cc35_ID_cf2643c5a8") == "ID_3be7cc35"
    assert extract_patient_id("a/b/ID_3be7cc35_ID_cf2643c5a8.nii.gz") == "ID_3be7cc35"
    with pytest.raises(ValueError):
        extract_patient_id("bad_name")


def test_consensus_multirater_3way_all_voting_patterns():
    # Cover all 5 distinct patterns across 5 voxels:
    # 0: unanimous (2,2,2) -> 2
    # 1: a1==a3!=a5 (1,1,5) -> 1
    # 2: a3==a5!=a1 (1,5,5) -> 5
    # 3: a1==a5!=a3 (1,5,1) -> 1
    # 4: 3-way tie (1,4,5) -> annot_3 wins -> 4
    a1 = np.array([[[2, 1, 1, 1, 1]]], dtype=np.uint8)
    a3 = np.array([[[2, 1, 5, 5, 4]]], dtype=np.uint16)
    a5 = np.array([[[2, 5, 5, 1, 5]]], dtype=np.uint16)
    cons = consensus_multirater_3way(a1, a3, a5)
    assert cons.dtype == np.uint8
    assert cons.ravel().tolist() == [2, 1, 5, 1, 4]


def test_reorient_nifti_to_las_flips_lps_correctly():
    # In NIfTI RAS+, +X=R/-X=L, +Y=A/-Y=P, +Z=S -> LPS diagonal is [-0.5, -0.5, +5.0].
    arr = np.zeros((4, 6, 3), dtype=np.int16)
    arr[0, 0, 2] = 777  # at L=0, P=0, S=2; after LPS->LAS, P=0 flips to A=5.
    aff_lps = np.diag([-0.5, -0.5, 5.0, 1.0])
    nii_lps = nib.Nifti1Image(arr, aff_lps)
    assert "".join(nib.aff2axcodes(nii_lps.affine)) == "LPS"

    nii_las = reorient_nifti_to_las(nii_lps)
    assert "".join(nib.aff2axcodes(nii_las.affine)) == "LAS"
    out = np.asarray(nii_las.dataobj)
    assert int(out[0, 5, 2]) == 777
    assert int(out[0, 0, 2]) == 0


def test_verify_zero_patient_overlap():
    verify_zero_patient_overlap({"a": {"p1", "p2"}, "b": {"p3"}, "c": {"p4"}})
    with pytest.raises(ValueError, match="Patient overlap"):
        verify_zero_patient_overlap({"train": {"p1", "p2"}, "test": {"p2", "p9"}})


def test_fetch_zip_member_any_compression_stored_and_deflated():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("stored.bin", b"A" * 1000 + b"XYZ", compress_type=zipfile.ZIP_STORED)
        zf.writestr("deflated.bin", b"Hello Medical Imaging " * 200, compress_type=zipfile.ZIP_DEFLATED)
    raw_zip = buf.getvalue()

    def mem_fetch(start: int, end: int) -> bytes:
        return raw_zip[start : end + 1]

    with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
        s_info = zf.getinfo("stored.bin")
        d_info = zf.getinfo("deflated.bin")
        assert fetch_zip_member_any_compression(mem_fetch, s_info) == b"A" * 1000 + b"XYZ"
        assert fetch_zip_member_any_compression(mem_fetch, d_info) == b"Hello Medical Imaging " * 200
