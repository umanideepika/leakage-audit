# Leakage and the reproducibility crisis in machine-learning-based science

- **Citation key:** kapoor2023leakage
- **Venue / Year:** Patterns 4(9):100804 / 2023
- **Link / DOI:** https://doi.org/10.1016/j.patter.2023.100804

## Problem
Is data leakage in ML-based science a set of isolated, field-specific mistakes, or a single, recurring failure mode that crosses disciplinary boundaries and needs a shared vocabulary and shared fixes?

## Approach
Cross-disciplinary literature survey identifying leakage instances across 17 fields; proposes an 8-type leakage taxonomy and a "model info sheet" reporting template intended to make a pipeline's leakage-relevant choices auditable regardless of field.

## Data & evaluation
Not a single-dataset empirical study — a survey-and-taxonomy paper. Evidence is the breadth of fields and paper count affected (294 papers across 17 fields, per fetched summary), not a controlled quantitative measurement of any one effect size.

## Findings
Leakage is not domain-specific: the same handful of mechanisms (train/test contamination, illegitimate features, sampling bias, and others) recur across genomics, political science, medicine, and ML methods papers alike, "in some cases, leading to wildly overoptimistic conclusions" (per fetched summary).

## Limitations
A taxonomy-and-survey contribution, not an injection-and-measurement protocol — proposes no severity parameter, no reference-set-based corrected estimator, and no bootstrap/equivalence-testing machinery of the kind LeakAudit implements (`evaluation/estimator.py`, `evaluation/bootstrap.py`, `evaluation/equivalence.py`).

## Relevance to LeakAudit
Already cited as a literature anchor in `docs/methodology.md` §13, prior to this session's verification pass — this note formalizes that citation with a checked DOI and venue. The 8-type taxonomy is the natural comparison point for LeakAudit's own 6-type taxonomy (`docs/methodology.md` §5): LeakAudit's L1–L6 is narrower (ML-pipeline-construction leakage specifically, medical-imaging-benchmark scoped) but goes further than Kapoor & Narayanan on exactly the axis their paper leaves open — a controlled, severity-parameterized injection-and-quantification protocol with a corrected estimator and bootstrap intervals, rather than a taxonomy and a reporting checklist.

## Quotable lines
- "17 fields where leakage has been found, collectively affecting 294 papers" (per fetched summary; verify against the published PDF before quoting in the manuscript).
