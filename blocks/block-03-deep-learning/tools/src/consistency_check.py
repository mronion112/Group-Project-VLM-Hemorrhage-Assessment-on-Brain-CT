"""Cls-Seg consistency diagnostics for Block 3 findings.json (contract v1.0).

This module detects internal classification contradictions and cross-branch
classification vs segmentation discrepancies without altering raw model
predictions or breaking findings.schema.json v1.0 (additionalProperties: false).
"""

from __future__ import annotations

import copy
from typing import Iterable

SUBTYPES: tuple[str, ...] = ("EDH", "SDH", "SAH", "IPH", "IVH")

CONSISTENCY_STATUSES: tuple[str, ...] = (
    "consistent",
    "uncertain_presence",
    "internal_mismatch",
    "subtype_mismatch",
    "cls_only",
    "seg_only",
)


def _sorted_subtypes(subtypes: Iterable[str] | None) -> list[str]:
    if subtypes is None:
        return []
    order = {name: idx for idx, name in enumerate(SUBTYPES)}
    return sorted(set(subtypes), key=lambda name: (order.get(name, len(SUBTYPES)), name))


def _format_warning_message(consistency_result: dict) -> str:
    """Build a concise human-readable warning message per INTERFACE_CONTRACT.md."""
    status = consistency_result.get("status", "unknown")
    details = consistency_result.get("details", {})
    if status == "uncertain_presence":
        return (
            "Classification presence is marked 'uncertain'; clinician review is required "
            "before reconciling classification and segmentation outputs."
        )
    if status == "internal_mismatch":
        reason = details.get("reason")
        if reason == "any_neg_sub_pos":
            subs = ", ".join(details.get("cls_subtypes") or []) or "none"
            return (
                f"Internal classification mismatch (Any_ICH=negative while subtypes=[{subs}] "
                "are positive); raw predictions preserved for review."
            )
        return (
            "Internal classification mismatch (Any_ICH=positive while no 5-subtype flag "
            "crossed its threshold); raw predictions preserved for review."
        )
    if status == "cls_only":
        subs = ", ".join(details.get("cls_subtypes") or []) or "unspecified"
        return (
            f"Classification detected ICH ({subs}) while segmentation produced an empty "
            "mask (0 mL); review top positive slices."
        )
    if status == "seg_only":
        subs = ", ".join(details.get("seg_subtypes") or []) or "unspecified"
        return (
            f"Segmentation produced a non-empty mask ({subs}) while classification "
            "presence is negative; inspect peak lesion slice to rule out artifact."
        )
    if status == "subtype_mismatch":
        cls_only = ", ".join(details.get("cls_only_subtypes") or []) or "none"
        seg_only = ", ".join(details.get("seg_only_subtypes") or []) or "none"
        return (
            f"Subtype disagreement between classification (cls_only=[{cls_only}]) and "
            f"segmentation (seg_only=[{seg_only}]); treat differing labels as differentials."
        )
    return f"Classification-segmentation consistency requires review ({status})."


def assess_consistency(
    cls_any_ich: bool,
    cls_subtypes_present: set[str] | list[str],
    seg_has_mask: bool,
    seg_subtypes_present: set[str] | list[str] | None = None,
    cls_top_slices: list[int] | None = None,
    seg_max_slice: int | None = None,
    cls_presence_label: str | None = None,
) -> dict:
    """Evaluate internal and cross-branch Cls-Seg consistency deterministically.

    Check priority:
    0. uncertain_presence: Cls presence.label is explicitly 'uncertain'.
    1. internal_mismatch: Cls Any_ICH disagrees with Cls 5-subtype predictions.
    2. cls_only: Cls positive for Any_ICH while Seg produces an empty mask.
    3. seg_only: Cls negative for Any_ICH while Seg produces a non-empty mask.
    4. subtype_mismatch: Both positive, but Cls and Seg subtype sets differ.
    5. consistent: No contradiction detected.
    """
    cls_sub = set(cls_subtypes_present)
    seg_sub = set(seg_subtypes_present) if seg_subtypes_present is not None else None

    if cls_presence_label == "uncertain":
        return {
            "status": "uncertain_presence",
            "needs_review": True,
            "details": {
                "presence_label": "uncertain",
                "cls_subtypes": _sorted_subtypes(cls_sub),
                "seg_has_mask": bool(seg_has_mask),
                "seg_subtypes": _sorted_subtypes(seg_sub) if seg_sub is not None else None,
            },
        }

    if not cls_any_ich and len(cls_sub) > 0:
        return {
            "status": "internal_mismatch",
            "needs_review": True,
            "details": {
                "reason": "any_neg_sub_pos",
                "cls_any_ich": False,
                "cls_subtypes": _sorted_subtypes(cls_sub),
                "seg_has_mask": bool(seg_has_mask),
            },
        }

    if cls_any_ich and len(cls_sub) == 0:
        return {
            "status": "internal_mismatch",
            "needs_review": True,
            "details": {
                "reason": "any_pos_sub_none",
                "cls_any_ich": True,
                "cls_subtypes": [],
                "seg_has_mask": bool(seg_has_mask),
            },
        }

    if cls_any_ich and not seg_has_mask:
        return {
            "status": "cls_only",
            "needs_review": True,
            "details": {
                "cls_subtypes": _sorted_subtypes(cls_sub),
                "cls_top_slices": list(cls_top_slices) if cls_top_slices is not None else [],
            },
        }

    if not cls_any_ich and seg_has_mask:
        return {
            "status": "seg_only",
            "needs_review": True,
            "details": {
                "seg_subtypes": _sorted_subtypes(seg_sub),
                "seg_max_slice": seg_max_slice,
            },
        }

    if cls_any_ich and seg_has_mask and seg_sub is not None and cls_sub != seg_sub:
        return {
            "status": "subtype_mismatch",
            "needs_review": True,
            "details": {
                "cls_only_subtypes": _sorted_subtypes(cls_sub - seg_sub),
                "seg_only_subtypes": _sorted_subtypes(seg_sub - cls_sub),
                "shared_subtypes": _sorted_subtypes(cls_sub & seg_sub),
            },
        }

    return {
        "status": "consistent",
        "needs_review": False,
        "details": {
            "cls_any_ich": bool(cls_any_ich),
            "seg_has_mask": bool(seg_has_mask),
            "subtypes": _sorted_subtypes(cls_sub),
        },
    }


def attach_consistency_to_findings(findings: dict, consistency_result: dict) -> dict:
    """Attach Cls-Seg consistency diagnostics inside warnings[] per contract v1.0.

    Raw presence and subtypes predictions are preserved verbatim. Consistent cases
    remain untouched; any needs_review=True result appends a structured warning and
    downgrades status='ok' to status='partial'.
    """
    doc = copy.deepcopy(findings)
    if not consistency_result.get("needs_review", False):
        return doc

    warnings = doc.get("warnings")
    if not isinstance(warnings, list):
        warnings = []
        doc["warnings"] = warnings

    warnings.append(
        {
            "code": "CLS_SEG_CONSISTENCY",
            "consistency_status": consistency_result["status"],
            "needs_review": True,
            "message": _format_warning_message(consistency_result),
            "details": copy.deepcopy(consistency_result.get("details", {})),
        }
    )

    if doc.get("status") == "ok":
        doc["status"] = "partial"

    return doc


def assess_findings_dict(
    findings: dict,
    seg_has_mask: bool | None = None,
    seg_subtypes_present: set[str] | list[str] | None = None,
    cls_top_slices: list[int] | None = None,
    seg_max_slice: int | None = None,
) -> dict:
    """Run assess_consistency directly from a findings.json v1.0 dictionary."""
    presence_label = findings.get("presence", {}).get("label")
    cls_any_ich = presence_label == "positive"
    subtypes_map = findings.get("subtypes", {})
    cls_subtypes = {
        name for name, entry in subtypes_map.items() if isinstance(entry, dict) and entry.get("present")
    }
    if seg_has_mask is None:
        seg_has_mask = findings.get("masks", {}).get("ich") is not None

    return assess_consistency(
        cls_any_ich=cls_any_ich,
        cls_subtypes_present=cls_subtypes,
        seg_has_mask=seg_has_mask,
        seg_subtypes_present=seg_subtypes_present,
        cls_top_slices=cls_top_slices,
        seg_max_slice=seg_max_slice,
        cls_presence_label=presence_label,
    )
