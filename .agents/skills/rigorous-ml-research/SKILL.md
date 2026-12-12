---
name: rigorous-ml-research
description: Use when conducting ML literature reviews, comparing SOTA architectures or benchmark leaderboards, auditing datasets or experimental metrics, designing model-improvement plans, or before claiming research findings are verified.
---

# Rigorous ML Research

## Overview

**Core principle:** Treat literature claims, benchmark numbers, and internal pipelines with adversarial skepticism. Violating a verification gate under time pressure invalidates the research conclusion.

## When to Use

- Surveying SOTA architectures, challenges, or papers to select candidate baselines.
- Auditing dataset splits, overlaps, class counts, or annotation semantics.
- Comparing experimental metrics across papers, models, or internal runs.
- Designing ablation studies, training roadmaps, or Go/No-Go evaluation gates.
- Do NOT skip under "tight deadline", "quick question", or "we already read the summary" pressures.

## The 6 Mandatory Verification Gates

Every gate below is required. Check each item directly against primary artifacts (full PDFs, official code, raw CSV/JSON/NIfTI headers).

### Gate 1: Task-Match, Compute-Scale & Current-Year Challenge Check
- Match exact problem formulation: label cardinality (binary vs multi-class/multi-label), single-task vs multi-task, 2D vs 3D, and spatial anisotropy.
- Match compute and data regime: distinguish single-GPU modest-data training from multi-GPU massive ensembles (e.g., 8x V100 with 18 checkpoints or 20k-scan pretraining).
- Query benchmarks up to the **current calendar year** before locking baselines; never freeze on older prestige winners without checking newer domain-specific challenges.
- Distinguish single-metric leaders (e.g., #1 Dice with `HD = inf`) from overall challenge winners.

### Gate 2: Metric-Formula, Formula Provenance & Physical-Unit Arithmetic Check
- **Strict Scientific Formula Provenance:** Every mathematical formula included in any report, handbook, or explanation MUST come verbatim from a verified peer-reviewed paper, standard textbook, or official benchmark specification, preserving its **original standard mathematical notation**, accompanied by a **complete symbol legend** defining every variable and a **formal citation** (`Author, Year, Venue, Eq./Sec.`).
- **Strict exclusion:** NEVER invent formulas or format implementation heuristics/pipeline rules (e.g., ad-hoc thresholds, custom loss drafts, `top2_mean`, `conv1/3`, post-processing rules) as mathematical equations. If a formula does not belong to a verified scientific document, **omit it completely**.
- Separate incompatible aggregation formulas: `Case-wise Mean`, `Case-wise Mean Present`, `Global Pooled`, and `Median (IQR)`; state exact surface tolerances (`NSD tau` in mm) and signed vs unsigned `RVD`. Return `None`/`null` for degenerate single-class `AUROC`/`AUPRC`.
- Compute physical units directly from actual file headers (`voxel <-> mm^3 <-> mL`, slice thickness `dz`) using Python arithmetic, never mental rounding, and state order-of-magnitude ratios accurately (e.g., `25 voxels` is `~0.031 mL` whereas `5 mL` is `~4,085 voxels`, roughly `163x` larger - never divide voxels by mm^3).

### Gate 3: Primary-Artifact Integrity & Anti-Cherry-Picking Check
- Read full PDFs (including Methods, Tables, Limitations), official training/inference scripts (`losses.py`, `submission.py`), and raw data files (including saved sample masks inside `.zip` archives) before making claims.
- **No invalid proxies:** `Dice == 0.0` proves `|Pred ∩ GT| == 0` (zero GT overlap), NOT `|Pred| == 0`. Never infer absent predictions without inspecting the predicted mask or counts.
- **No cherry-picked table ranges:** Quote the full range across all rows in a benchmark table, verify which exact model variant ran in each table, and quote READMEs verbatim before claiming a README-vs-code contradiction.
- **Paywall honesty:** Tag inaccessible full texts `[UNVERIFIED - PAYWALLED]` or `[CODE + ABSTRACT VERIFIED - PAPER PAYWALLED]` and never rank paywalled abstracts alongside full-PDF baselines.

### Gate 4: Fair Ablation, Held-Out Negative & Full-Split Anti-Leakage Check
- Separate architecture gains from data gains with a **Fixed-Data Tier** (identical training data, splits, and augmentation across candidate models) before adding SSL or external datasets in Tier 2.
- Run pairwise patient-ID/prefix overlap checks against **ALL** splits (`Train + Val + Test`), never `Test` alone, and align `CV` vs single-split validation baselines apples-to-apples.
- Whenever the primary dataset has 100% positive cases, define a deduplicated **Held-Out Normal / Negative Cohort** to measure `Specificity` and false-positive volume before running GPU sweeps.

### Gate 5: Two-Tier Clear & Concise Docs, Checklists & Links
- **Two-Tier Docs (Clear + Concise):** Keep Tier-1 working docs (`docs/*.md`) and replies easy to understand without bloat: 1 clear idea per short sentence, direct paths (`data_raw/...`), tight tables, zero filler phrases. Keep deep PDF/table proofs in Tier-2 folders (`docs/paper_reviews/`, `docs/explanations/`).
- **Checklist per Section:** End every major section of working docs and plans with a short action checklist (`- [ ]` / `- [x]`).
- **Plain-Language Reference & Single Source of Truth:** Define jargon simply in a consolidated file (`REFERENCE_GLOSSARY_AND_FORMULAS.md`); combine contract + checklist (`EVALUATION_CONTRACT.md`); remove superseded docs instead of spawning extra `.md` files.
- Verify zero broken relative links and zero em-dashes across all files.

### Gate 6: Mandatory Fresh-Context Adversarial Self-Audit
- Before marking any multi-paper review, dataset audit, or benchmark synthesis complete, dispatch a **fresh-context read-only subagent** instructed to disprove your arithmetic, units, proxies, table ranges, links, data splits, and fairness assumptions.
- Fix every confirmed defect and re-run deterministic checks before presenting final results. See [references/audit-checklist.md](references/audit-checklist.md) for the subagent prompt and checklist template.

## Required Output Structure

When answering technical evaluation, paper comparison, or planning requests under this skill, structure your response with:
1. **Verification Status & Task Match:** State explicitly what was checked (`FULL PDF`, `CODE`, `RAW MASK/CSV`, `WEB`) and whether baselines match task/year/scale.
2. **Physical Units & Cited Metric Definitions:** Include plain-language definitions (or link `REFERENCE_GLOSSARY_AND_FORMULAS.md`), exact unit math, and ONLY peer-reviewed/textbook formulas with symbol legends and formal citations.
3. **Fair Gates & Anti-Leakage Preconditions:** List concrete Pass/Fail preconditions (Tier-1 fixed data, full-split overlap = 0, held-out negatives) before recommending GPU spend.
4. **Checklist & Self-Audit Status:** Summarize verified vs pending gates and independent audit status.

## Red Flags - STOP and Verify

| Rationalization / Symptom | Reality Check |
| :--- | :--- |
| "Tight deadline, just confirm the headline winner quickly." | Speeding past Gate 1 or 3 wastes GPU hours on wrong-task or leaked baselines. |
| "`Dice == 0.0` means the model predicted nothing." | Mathematically false: `Dice == 0` also occurs when a mask exists in the wrong location. |
| "Just report the 2-3 weakest rows to summarize 3D failure." | Cherry-picking ranges destroys credibility; report the full min-max table range and exact variant name. |
| "Only check external data overlap against `test.csv`." | Val/Train overlap silently invalidates CV and Tier comparisons; check ALL splits. |
| "Everyone knows what AUROC / AUPRC / NSD / IQR mean." | Undefined jargon hides formula mismatches (`Mean` vs `Median`, `Global` vs `Case-wise`); always define clearly. |
| "I already double-checked my own report, no subagent needed." | Self-review shares blind spots; a fresh-context adversarial auditor catches errors you missed. |
| "Add a custom formula or `[Code]` equation block to formalize a pipeline heuristic." | Forbidden: mathematical formulas require verified peer-reviewed/textbook provenance, exact notation, complete symbol legend, and formal citation; omit otherwise. |
| "Create a new top-level `.md` file for every follow-up question." | Sprawl kills clarity: merge overlapping reference/tracking files and delete superseded docs. |
| "Write long filler paragraphs with buried conclusions in Tier-1 docs." | Use Tier-2 (`paper_reviews/`) for long proofs; keep Tier-1 short, clear, path-first, and end every major section with a checklist. |
