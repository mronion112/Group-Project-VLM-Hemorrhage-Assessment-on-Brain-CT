# Reusable Verification Checklist & Adversarial Auditor Prompt

Reference guide for `rigorous-ml-research`. Use this template during Step Gate checks and before declaring any research synthesis finished.

## 1. Quick Pre-Claim Pass/Fail Checklist

- [ ] **Current-Year Check:** Searched challenges/papers up to current calendar year for the exact sub-task (not only famous older benchmarks).
- [ ] **Exact Task & Scale Match:** Separated binary vs N-class, single-task vs multi-task, 1-GPU vs multi-GPU 18-model ensembles.
- [ ] **Metric Formulas Locked:** Specified `Case-wise Mean`, `Mean Present`, `Global Pooled`, `Median (IQR)`, exact surface tolerance `tau` (mm), signed vs unsigned `RVD`, and `null` on single-class `AUROC/AUPRC`.
- [ ] **Physical Units Computed:** Calculated exact `voxel <-> mm^3 <-> mL` conversions from real dataset headers in Python (never guessed).
- [ ] **Raw Artifacts Inspected:** Parsed saved `.nii.gz`/`.zip` masks, full tables, and source code lines (`losses.py`, `postproc`) directly; zero false `Dice == 0 -> Pred == 0` proxies.
- [ ] **Honest Sourcing:** Full table ranges quoted (`min..max`), exact model variants named (`SAM 3` vs `MedSAM-3`), paywalled papers tagged `[PAYWALLED]`, READMEs quoted verbatim.
- [ ] **Full-Split Anti-Leakage + Normal Cohort:** Overlap checked across `Train + Val + Test` (`= 0`); held-out normal/negative cohort defined if main split is 100% positive.
- [ ] **Tier-1 / Tier-2 Fairness:** Fixed-Data Tier separates architecture comparisons from SSL/external data additions; `CV` compared to `CV`, `Val` compared to `Val`.
- [ ] **Strict Formula Provenance:** Every mathematical equation comes verbatim from a verified paper/textbook/standard with exact notation, complete symbol legend, and formal citation; zero invented or code-heuristic formulas.
- [ ] **Jargon Defined:** Plain-language definitions inline or linked via a single consolidated reference file (`REFERENCE_GLOSSARY_AND_FORMULAS.md`).
- [ ] **Two-Tier Clear & Concise Docs:** Tier-1 working docs use direct paths, tight tables, zero filler prose, end every major section with a short checklist, and have zero superseded/overlapping docs.
- [ ] **Fresh-Context Self-Audit Run & Patched:** Independent subagent audited files and every confirmed bug is fixed and re-verified.

## 2. Fresh-Context Adversarial Self-Auditor Prompt Template

Dispatch a `research` subagent with a fresh context window using this prompt pattern:

```text
You are an independent Adversarial Self-Auditor reviewing <TARGET_FILES_AND_ARTIFACT_DIRS>.
Assume hidden bugs, unit errors, invalid proxies, cherry-picking, or fairness gaps exist until disproven against raw files, PDFs, code, and data headers.

Inspect primary files directly and report:
1. Factual, Arithmetic, Physical-Unit & Cross-File Discrepancies (cite exact file paths & line numbers).
2. Invalid Proxies, Omitted Raw Artifacts, or Cherry-Picked Table Ranges.
3. Missing Fairness Gates, Split Leakage Risks (across Train+Val+Test), or Unheld Negative Evaluations.
4. Undefined Technical Jargon needing plain-language glossary definitions.
5. Pass/Fail Verification Matrix across all workflow steps.
6. Uncited, Invented, or Legend-Missing Formulas, plus Redundant/Superseded Doc Bloat.
```
