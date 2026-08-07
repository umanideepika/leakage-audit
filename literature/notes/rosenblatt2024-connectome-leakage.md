# Data leakage inflates prediction performance in connectome-based machine learning models

- **Citation key:** rosenblatt2024connectome
- **Venue / Year:** Nature Communications 15:1829 / 2024
- **Link / DOI:** https://doi.org/10.1038/s41467-024-46150-w

## Problem
Among the several distinct ways leakage can enter a connectome-based (brain-network) predictive-modeling pipeline, which ones actually matter — do they all inflate performance comparably, or do a few mechanisms dominate?

## Approach
Systematically tests feature-selection leakage, covariate-based leakage, and subject leakage (repeated/related subjects across folds) across more than 400 pipeline configurations, spanning four large neuroimaging datasets and three phenotype-prediction targets.

## Data & evaluation
Four large connectome datasets; three predicted phenotypes; over 400 (leakage-type × pipeline-configuration) combinations — a genuine factorial design, not a single before/after comparison.

## Findings
"Data leakage via feature selection and repeated subjects drastically inflates prediction performance, whereas other forms of leakage have more minor effects" (per fetched summary) — not all leakage types are equally dangerous, and the two worst (L1b/feature-selection-shaped, and L3/subject-shaped in LeakAudit's own taxonomy) are exactly the two LeakAudit's own severity-sweep experiment targets. Small datasets are shown to exacerbate leakage's effect — directly relevant to LeakAudit's own small-D_ref power problem.

## Limitations
Neuroimaging-general (functional connectomes), not disease- or dataset-specific to Alzheimer's/OASIS; no severity-continuum injection (leakage is present/absent per pipeline configuration, not dialed via a continuous ρ) and no reference-set/DiD-style corrected estimator of the kind LeakAudit's §6.3 implements.

## Relevance to LeakAudit
The closest prior work to LeakAudit's own six-type taxonomy that is *not* Alzheimer's-specific — a useful check that LeakAudit's taxonomy is consistent with, not idiosyncratic to, the broader neuroimaging-ML leakage literature. Its finding that "small datasets exacerbate the effects of leakage" is independent, published corroboration of exactly the power problem LeakAudit's own `experiments/002-subject-wise-split/README.md` self-diagnoses (21 working-set subjects, every CI containing zero) — this is worth citing directly when framing that limitation, since it turns "our sample was too small" from an isolated confession into an expected, literature-consistent property of small-cohort leakage studies.

## Quotable lines
- "Data leakage via feature selection and repeated subjects drastically inflates prediction performance, whereas other forms of leakage have more minor effects" (per fetched summary; verify against the published PDF before quoting in the manuscript).
