# Leakage and the reproducibility crisis in machine-learning-based science

- **Citation key:** kapoor2023leakage
- **Venue / Year:** Patterns 4(9):100804 / 2023
- **Link / DOI:** https://doi.org/10.1016/j.patter.2023.100804

## Problem
Is data leakage in ML-based science a set of isolated, field-specific mistakes, or one recurring failure mode that needs a shared vocabulary and shared fixes?

## Approach
Cross-disciplinary survey of leakage across 17 fields. Proposes an 8-type leakage taxonomy and a "model info sheet" reporting template that makes a pipeline's leakage-relevant choices auditable in any field.

## Data & evaluation
A survey and taxonomy, not a single-dataset study. The evidence is breadth (294 papers across 17 fields, per fetched summary), not a controlled measurement of any one effect size.

## Findings
Leakage is not domain-specific. The same few mechanisms (train/test contamination, illegitimate features, sampling bias, and others) recur in genomics, political science, medicine and ML methods papers, "in some cases, leading to wildly overoptimistic conclusions" (per fetched summary).

## Limitations
No injection-and-measurement protocol: no severity parameter, no reference-set corrected estimator, and no bootstrap or equivalence testing of the kind LeakAudit implements (`evaluation/estimator.py`, `evaluation/bootstrap.py`, `evaluation/equivalence.py`).

## Relevance to LeakAudit
Cited as a literature anchor in `docs/methodology.md` §13; this note records the checked DOI and venue. Their 8-type taxonomy is the comparison point for LeakAudit's 6-type taxonomy (`docs/methodology.md` §5). LeakAudit's L1–L6 is narrower (pipeline-construction leakage in medical-imaging benchmarks) but adds what Kapoor and Narayanan leave open: a controlled, severity-parameterized injection protocol with a corrected estimator and bootstrap intervals.

## Quotable lines
- "17 fields where leakage has been found, collectively affecting 294 papers" (per fetched summary; check against the published PDF before quoting).
