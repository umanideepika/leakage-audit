# Convolutional Neural Networks for Classification of Alzheimer's Disease: Overview and Reproducible Evaluation

- **Citation key:** wen2020convolutional
- **Venue / Year:** Medical Image Analysis 63:101694 / 2020 (preprint 2019, arXiv:1904.07773)
- **Link / DOI:** https://doi.org/10.1016/j.media.2020.101694, https://arxiv.org/abs/1904.07773

## Problem
How much of the reported performance in the CNN-for-Alzheimer's literature is trustworthy, and can one open, reproducible framework evaluate the reviewed approaches on equal, leakage-free terms?

## Approach
Systematic review of 30+ CNN-for-AD papers, each checked for methodological validity (participant selection, preprocessing, validation procedure), plus an open-source framework (Clinica) that reimplements representative architectures under a controlled, documented protocol on ADNI/AIBL/OASIS.

## Data & evaluation
ADNI, AIBL, OASIS; T1-weighted structural MRI. Standard CNN architectures reimplemented for a head-to-head, leakage-controlled comparison instead of relying on each paper's reported number.

## Findings
"More than half of the surveyed papers may have suffered from data leakage" (per fetched summary). This was the first large-scale demonstration in the field that leakage is widespread rather than isolated.

## Limitations
Predates a formal leakage taxonomy (Kapoor & Narayanan 2023) and a severity-parameterized injection protocol. Leakage is flagged as present or absent per paper; no corrected effect size with an interval is estimated.

## Relevance to LeakAudit
The foundational reproducibility precedent in this area. Wen et al. build an open, correct benchmark framework for CNN architectures; LeakAudit does the analogous thing for leakage (taxonomy plus an injection and quantification protocol). Clinica's train/val/test rules are a useful comparison for LeakAudit's split construction (`splits/strategies.py`, `injection/severity_split.py`).

## Quotable lines
- "More than half of the surveyed papers may have suffered from data leakage" (per fetched summary; check exact wording and page against the published PDF before quoting).
