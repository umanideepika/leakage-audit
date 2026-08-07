# Convolutional Neural Networks for Classification of Alzheimer's Disease: Overview and Reproducible Evaluation

- **Citation key:** wen2020convolutional
- **Venue / Year:** Medical Image Analysis 63:101694 / 2020 (preprint 2019, arXiv:1904.07773)
- **Link / DOI:** https://doi.org/10.1016/j.media.2020.101694 — https://arxiv.org/abs/1904.07773

## Problem
Across the published CNN-for-Alzheimer's-classification literature, how much of the reported performance is trustworthy, and can a single open, reproducible framework put every reviewed approach on equal, leakage-free footing?

## Approach
Systematic review of 30+ CNN-for-AD papers, auditing each for methodological validity (participant selection, preprocessing, validation procedure), paired with an open-source reproducible framework (Clinica) reimplementing representative architectures under a controlled, documented protocol on ADNI/AIBL/OASIS.

## Data & evaluation
ADNI, AIBL, OASIS; T1-weighted structural MRI; standard CNN architectures reimplemented for head-to-head, leakage-controlled comparison rather than trusting each paper's self-reported number.

## Findings
"More than half of the surveyed papers may have suffered from data leakage" (per fetched summary) — the field's first large-scale demonstration that this is a widespread, not isolated, failure mode, three years before "data leakage" became the field's standard term for it (per the user-supplied review's own timeline).

## Limitations
Predates a formalized leakage taxonomy (Kapoor & Narayanan 2023) or a severity-parameterized injection protocol — flags leakage as present/absent per paper rather than quantifying a corrected effect size with an interval.

## Relevance to LeakAudit
The field's foundational reproducibility precedent and the direct ancestor of the "build an open, correct benchmark framework" move LeakAudit itself makes, one field over (general leakage taxonomy + injection/quantification protocol, vs. Wen et al.'s CNN-architecture-specific reproducible framework). Clinica's train/val/test discipline is a template worth comparing LeakAudit's own split-construction rules (`splits/strategies.py`, `injection/severity_split.py`) against directly.

## Quotable lines
- "More than half of the surveyed papers may have suffered from data leakage" (per fetched summary; verify exact wording and page against the published PDF before quoting in the manuscript).
