---
trigger: always_on
description: Core rules for concise two-tier docs, strict scientific formula provenance, and rigorous ML research in this repo.
---

# Research & Documentation Rules

1. **Two-Tier Docs (Clear + Concise):** Keep Tier-1 working docs (`docs/*.md`) and chat replies easy to understand without bloat: 1 idea per short sentence, direct paths (`data_raw/...`), tight tables, zero filler phrases. Keep exhaustive PDF/table proofs in Tier-2 folders (`docs/paper_reviews/`, `docs/explanations/`).
2. **Checklist per Section:** End every major section of working docs and plans with a concise action checklist (`- [ ]` / `- [x]`).
3. **Strict Formula Provenance:** Write mathematical formulas ONLY from verified peer-reviewed papers, textbooks, or official standards using verbatim notation, a complete symbol legend, and formal citation. Omit uncited or code-heuristic formulas completely.
4. **Exact Units & Metrics:** Compute physical units (`voxel <-> mm^3 <-> mL`) from real file headers in Python; never mix incompatible metric formulas (`Mean` vs `Median`, `Global` vs `Case-wise`).
5. **Lean Single-Source Docs:** Update existing core files rather than spawning overlapping `.md` files; delete superseded docs.
6. **Self-Audit:** For literature reviews, dataset audits, or benchmark plans, load skill `rigorous-ml-research` and run a fresh-context subagent audit before finalizing.
