"""Unit tests for Cls-Seg consistency diagnostics and findings.json v1.0 compliance."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from consistency_check import (  # noqa: E402
    CONSISTENCY_STATUSES,
    SUBTYPES,
    assess_consistency,
    assess_findings_dict,
    attach_consistency_to_findings,
)
from validate_output import validate_findings  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[4]
REAL_CONTRACT_CASE = REPO_ROOT / "contract-cases" / "ID_db89259c_ID_2c20aff0f9" / "findings.json"

BASE_FINDINGS = {
    "schema_version": "1.0",
    "case_id": "synthetic-consistency-case",
    "status": "ok",
    "created_at_utc": "2026-12-12T00:00:00Z",
    "source_artifact_ids": ["bhsd:synthetic"],
    "model_name": "synthetic",
    "model_version": "v0",
    "weights_hash": "sha256:0",
    "config_hash": "sha256:0",
    "input_space_id": "synthetic:block2:v1",
    "presence": {"label": "positive", "score": 0.91, "threshold": 0.42},
    "subtypes": {
        "EDH": {"score": 0.05, "present": False},
        "SDH": {"score": 0.80, "present": True},
        "SAH": {"score": 0.12, "present": False},
        "IPH": {"score": 0.10, "present": False},
        "IVH": {"score": 0.03, "present": False},
    },
    "masks": {
        "ich": {"artifact": "mask_ich.nii.gz", "space_id": "synthetic:block2:v1"},
        "subtype": {"artifact": "mask_subtype.nii.gz", "space_id": "synthetic:block2:v1"},
    },
    "localization": {
        "status": "mask-derived",
        "side": "left",
        "regions": [],
        "coordinate_system": "RAS+",
    },
    "heatmaps": [],
    "warnings": [],
    "errors": [],
}


class TestConsistencyCheck(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(SUBTYPES, ("EDH", "SDH", "SAH", "IPH", "IVH"))
        self.assertEqual(
            set(CONSISTENCY_STATUSES),
            {
                "consistent",
                "uncertain_presence",
                "internal_mismatch",
                "subtype_mismatch",
                "cls_only",
                "seg_only",
            },
        )

    def test_consistent_positive_and_negative(self):
        res_pos = assess_consistency(
            cls_any_ich=True,
            cls_subtypes_present={"SDH", "IPH"},
            seg_has_mask=True,
            seg_subtypes_present={"IPH", "SDH"},
        )
        self.assertEqual(res_pos["status"], "consistent")
        self.assertFalse(res_pos["needs_review"])
        self.assertEqual(res_pos["details"]["subtypes"], ["SDH", "IPH"])

        res_pos_no_seg_sub = assess_consistency(
            cls_any_ich=True,
            cls_subtypes_present=["SDH"],
            seg_has_mask=True,
            seg_subtypes_present=None,
        )
        self.assertEqual(res_pos_no_seg_sub["status"], "consistent")
        self.assertFalse(res_pos_no_seg_sub["needs_review"])

        res_neg = assess_consistency(
            cls_any_ich=False,
            cls_subtypes_present=[],
            seg_has_mask=False,
            seg_subtypes_present=set(),
        )
        self.assertEqual(res_neg["status"], "consistent")
        self.assertFalse(res_neg["needs_review"])

    def test_internal_mismatch_both_directions(self):
        res_neg_pos = assess_consistency(
            cls_any_ich=False,
            cls_subtypes_present=["EDH"],
            seg_has_mask=False,
        )
        self.assertEqual(res_neg_pos["status"], "internal_mismatch")
        self.assertTrue(res_neg_pos["needs_review"])
        self.assertEqual(res_neg_pos["details"]["reason"], "any_neg_sub_pos")
        self.assertEqual(res_neg_pos["details"]["cls_subtypes"], ["EDH"])

        res_pos_none = assess_consistency(
            cls_any_ich=True,
            cls_subtypes_present=[],
            seg_has_mask=True,
        )
        self.assertEqual(res_pos_none["status"], "internal_mismatch")
        self.assertTrue(res_pos_none["needs_review"])
        self.assertEqual(res_pos_none["details"]["reason"], "any_pos_sub_none")

    def test_cls_only_and_seg_only(self):
        res_cls = assess_consistency(
            cls_any_ich=True,
            cls_subtypes_present={"SAH"},
            seg_has_mask=False,
            cls_top_slices=[12, 13],
        )
        self.assertEqual(res_cls["status"], "cls_only")
        self.assertTrue(res_cls["needs_review"])
        self.assertEqual(res_cls["details"]["cls_top_slices"], [12, 13])

        res_seg = assess_consistency(
            cls_any_ich=False,
            cls_subtypes_present=[],
            seg_has_mask=True,
            seg_subtypes_present={"IPH"},
            seg_max_slice=18,
        )
        self.assertEqual(res_seg["status"], "seg_only")
        self.assertTrue(res_seg["needs_review"])
        self.assertEqual(res_seg["details"]["seg_max_slice"], 18)
        self.assertEqual(res_seg["details"]["seg_subtypes"], ["IPH"])

    def test_subtype_mismatch(self):
        res = assess_consistency(
            cls_any_ich=True,
            cls_subtypes_present={"EDH", "IPH"},
            seg_has_mask=True,
            seg_subtypes_present={"SDH", "IPH"},
        )
        self.assertEqual(res["status"], "subtype_mismatch")
        self.assertTrue(res["needs_review"])
        self.assertEqual(res["details"]["cls_only_subtypes"], ["EDH"])
        self.assertEqual(res["details"]["seg_only_subtypes"], ["SDH"])
        self.assertEqual(res["details"]["shared_subtypes"], ["IPH"])

    def test_attach_consistency_preserves_raw_predictions_and_passes_schema(self):
        # Consistent case stays ok with empty warnings
        res_ok = assess_consistency(True, {"SDH"}, True, {"SDH"})
        out_ok = attach_consistency_to_findings(BASE_FINDINGS, res_ok)
        self.assertEqual(out_ok["status"], "ok")
        self.assertEqual(out_ok["warnings"], [])
        self.assertEqual(out_ok["presence"], BASE_FINDINGS["presence"])
        self.assertEqual(out_ok["subtypes"], BASE_FINDINGS["subtypes"])
        self.assertEqual(validate_findings(out_ok), [])

        # All 5 mismatch/review statuses downgrade status='ok' -> 'partial', preserve raw predictions, pass schema v1.0
        mismatch_cases = [
            assess_consistency(False, {"SDH"}, False),
            assess_consistency(True, set(), True),
            assess_consistency(True, {"SDH"}, False, cls_top_slices=[5, 6]),
            assess_consistency(False, set(), True, {"SDH"}, seg_max_slice=10),
            assess_consistency(True, {"EDH"}, True, {"SDH"}),
            assess_consistency(False, set(), True, {"SDH"}, cls_presence_label="uncertain"),
        ]
        for res in mismatch_cases:
            base_copy = copy.deepcopy(BASE_FINDINGS)
            if res["status"] == "uncertain_presence":
                base_copy["presence"] = {"label": "uncertain", "score": 0.49, "threshold": 0.5}
                base_copy["subtypes"]["SDH"]["present"] = False
            elif res["status"] == "internal_mismatch" and res["details"]["reason"] == "any_neg_sub_pos":
                base_copy["presence"] = {"label": "negative", "score": 0.2, "threshold": 0.5}
            elif res["status"] == "internal_mismatch":
                base_copy["subtypes"]["SDH"]["present"] = False
            elif res["status"] == "seg_only":
                base_copy["presence"] = {"label": "negative", "score": 0.2, "threshold": 0.5}
                base_copy["subtypes"]["SDH"]["present"] = False
            elif res["status"] == "cls_only":
                base_copy["masks"]["ich"] = None

            snap_presence = copy.deepcopy(base_copy["presence"])
            snap_subtypes = copy.deepcopy(base_copy["subtypes"])
            out = attach_consistency_to_findings(base_copy, res)

            self.assertEqual(out["status"], "partial")
            self.assertEqual(out["presence"], snap_presence)
            self.assertEqual(out["subtypes"], snap_subtypes)
            self.assertEqual(len(out["warnings"]), 1)
            self.assertEqual(out["warnings"][0]["code"], "CLS_SEG_CONSISTENCY")
            self.assertEqual(out["warnings"][0]["consistency_status"], res["status"])
            self.assertTrue(out["warnings"][0]["needs_review"])
            self.assertIsInstance(out["warnings"][0]["message"], str)
            self.assertGreater(len(out["warnings"][0]["message"].strip()), 0)
            self.assertEqual(validate_findings(out), [])

    def test_uncertain_presence_handled_without_false_negative(self):
        uncertain_doc = copy.deepcopy(BASE_FINDINGS)
        uncertain_doc["presence"] = {"label": "uncertain", "score": 0.48, "threshold": 0.5}
        uncertain_doc["subtypes"]["SDH"]["present"] = False
        res = assess_findings_dict(uncertain_doc, seg_has_mask=True, seg_subtypes_present=["SDH"])
        self.assertEqual(res["status"], "uncertain_presence")
        self.assertTrue(res["needs_review"])
        self.assertEqual(res["details"]["presence_label"], "uncertain")

        attached = attach_consistency_to_findings(uncertain_doc, res)
        self.assertEqual(attached["status"], "partial")
        self.assertEqual(attached["presence"]["label"], "uncertain")
        self.assertEqual(attached["subtypes"], uncertain_doc["subtypes"])
        self.assertIsInstance(attached["warnings"][0]["message"], str)
        self.assertGreater(len(attached["warnings"][0]["message"].strip()), 0)
        self.assertEqual(validate_findings(attached), [])

    def test_real_contract_case_smoke(self):
        # Self-contained regression payload matching real contract-case any_pos_sub_none failure
        regression_findings = copy.deepcopy(BASE_FINDINGS)
        regression_findings["case_id"] = "ID_db89259c_ID_2c20aff0f9"
        regression_findings["presence"] = {"label": "positive", "score": 0.848078, "threshold": 0.5}
        for sub in SUBTYPES:
            regression_findings["subtypes"][sub] = {"score": 0.40, "present": False}
        regression_findings["masks"]["subtype"] = None

        res = assess_findings_dict(regression_findings)
        self.assertEqual(res["status"], "internal_mismatch")
        self.assertEqual(res["details"]["reason"], "any_pos_sub_none")
        self.assertTrue(res["needs_review"])
        attached = attach_consistency_to_findings(regression_findings, res)
        self.assertEqual(attached["status"], "partial")
        self.assertGreater(len(attached["warnings"][0]["message"].strip()), 0)
        self.assertEqual(validate_findings(attached), [])

        if REAL_CONTRACT_CASE.exists():
            real_doc = json.loads(REAL_CONTRACT_CASE.read_text(encoding="utf-8"))
            real_res = assess_findings_dict(real_doc)
            self.assertIn(real_res["status"], CONSISTENCY_STATUSES)
            real_attached = attach_consistency_to_findings(real_doc, real_res)
            self.assertEqual(validate_findings(real_attached), [])


if __name__ == "__main__":
    unittest.main()
