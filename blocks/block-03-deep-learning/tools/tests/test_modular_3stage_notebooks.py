"""Unit and contract tests for the modular Block 3 notebooks (01 Data, 02 Classification, 03 2D/2.5D Seg, 03b 3D Seg)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

BLOCK3_DIR = Path(__file__).resolve().parents[2]
NB_DIR = BLOCK3_DIR / "notebooks"
GEN_DIR = BLOCK3_DIR / "tools" / "scripts"

NB01 = NB_DIR / "01_Block3_Data_Preprocessing.ipynb"
NB02 = NB_DIR / "02_Block3_Classification.ipynb"
NB03 = NB_DIR / "03_Block3_Segmentation.ipynb"
NB03B = NB_DIR / "03b_Block3_Segmentation_3D.ipynb"

GEN01 = GEN_DIR / "build_01_data_prep_colab.py"
GEN02 = GEN_DIR / "build_02_classification_colab.py"
GEN03 = GEN_DIR / "build_03_segmentation_colab.py"
GEN03B = GEN_DIR / "build_03b_segmentation_3d_colab.py"


def _strip_shell_magics(source: str) -> str:
    lines = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("!"):
            indent = line[: len(line) - len(stripped)]
            lines.append(f"{indent}pass")
        else:
            lines.append(line)
    return "\n".join(lines)


def _code_source(nb: dict) -> str:
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def test_modular_notebooks_exist_valid_nbformat_and_parse_ast():
    for gen, nb_path in ((GEN01, NB01), (GEN02, NB02), (GEN03, NB03), (GEN03B, NB03B)):
        assert gen.is_file(), f"Missing generator {gen}"
        assert nb_path.is_file(), f"Missing notebook {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 8
        for idx, cell in enumerate(nb["cells"]):
            src = "".join(cell["source"])
            assert src.strip(), f"Empty cell {idx} in {nb_path.name}"
            assert "\u2014" not in src, f"Forbidden em-dash in {nb_path.name} cell {idx}"
            if cell["cell_type"] == "code":
                ast.parse(_strip_shell_magics(src))
        assert "\u2014" not in gen.read_text(encoding="utf-8")

    for doc_name in ("docs/CITATIONS.md", "tools/README.md", "Report.md"):
        doc_path = BLOCK3_DIR / doc_name
        assert "\u2014" not in doc_path.read_text(encoding="utf-8"), f"Forbidden em-dash in {doc_name}"


def test_nb01_embedded_splits_exact_and_disjoint():
    nb = json.loads(NB01.read_text(encoding="utf-8"))
    src = next(
        "".join(c["source"])
        for c in nb["cells"]
        if c["cell_type"] == "code" and "SPLITS = {" in "".join(c["source"])
    )
    ns: dict = {}
    exec(src, ns)
    splits = ns["SPLITS"]
    assert len(splits["train"]) == 134
    assert len(splits["validation"]) == 28
    assert len(splits["test"]) == 30
    assert set(splits["train"]).isdisjoint(splits["validation"])
    assert set(splits["train"]).isdisjoint(splits["test"])
    assert set(splits["validation"]).isdisjoint(splits["test"])


def test_shared_bundle_contract_and_decoupled_execution():
    src01 = _code_source(json.loads(NB01.read_text(encoding="utf-8")))
    src02 = _code_source(json.loads(NB02.read_text(encoding="utf-8")))
    src03 = _code_source(json.loads(NB03.read_text(encoding="utf-8")))
    src03b = _code_source(json.loads(NB03B.read_text(encoding="utf-8")))

    # Shared uncompressed tar + manifest + split .npy layout across all notebooks
    for src in (src01, src02, src03, src03b):
        assert "bhsd_processed_512.tar" in src
        assert "manifest.json" in src
        assert "_x.npy" in src

    assert "_y.npy" in src01 and "_m.npy" in src01
    assert "_y.npy" in src02
    assert "_m.npy" in src03
    assert "_m.npy" in src03b

    # Session 01 downloads BHSD once; Sessions 02, 03, & 03b do NOT re-download label_192.zip
    assert "label_192.zip" in src01
    assert "label_192.zip" not in src02
    assert "label_192.zip" not in src03
    assert "label_192.zip" not in src03b

    # Configurable experiment knobs in 02, 03 (2D/2.5D), and 03b (3D)
    for token in ("EXPERIMENT_NAME", "BACKBONE", "USE_STAGE2_SEQ", "build_25d_classifier", "densenet121", "convnext_tiny"):
        assert token in src02
    for token in (
        "EXPERIMENT_NAME",
        "SLICE_MODE",
        "IN_CHANNELS",
        '"2.5d"',
        '"2d"',
        "ARCH",
        "LOSS_TYPE",
        "build_seg_model",
        "attention_unet",
        "swinunetr",
        "DiceFocalLoss",
    ):
        assert token in src03
    for token in (
        "EXPERIMENT_NAME",
        "ARCH_3D",
        "PATCH_SIZE",
        "sliding_window_inference",
        "segresnet3d",
        "segresnetds3d",
        "swinunetr3d",
        "spatial_dims=3",
    ):
        assert token in src03b

    # Kaggle & Colab dual-environment compatibility checks
    for src in (src01, src02, src03, src03b):
        assert "IS_KAGGLE" in src
        assert '"/kaggle/working"' in src or "/kaggle/working" in src
        assert "/kaggle/tmp" in src
    for src in (src02, src03, src03b):
        assert '"/kaggle/input"' in src
        assert "def pack_zip(" in src
        assert "CUSTOM_BUNDLE_TAR" in src
