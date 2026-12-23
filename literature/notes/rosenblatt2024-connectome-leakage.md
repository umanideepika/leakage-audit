# Data leakage inflates prediction performance in connectome-based machine learning models

- **Citation key:** rosenblatt2024connectome
- **Venue / Year:** Nature Communications 15:1829 / 2024
- **Link / DOI:** https://doi.org/10.1038/s41467-024-46150-w

## Problem
Of the ways leakage can enter a connectome-based predictive-modeling pipeline, which ones matter? Do they inflate performance comparably, or do a few dominate?

## Approach
Tests feature-selection leakage, covariate-based leakage and subject leakage (repeated or related subjects across folds) in more than 400 pipeline configurations, on four large neuroimaging datasets and three phenotype targets.

## Data & evaluation
Four large connectome datasets, three phenotypes, over 400 (leakage type × pipeline configuration) combinations. A factorial design, not a single before/after comparison.

## Findings
"Data leakage via feature selection and repeated subjects drastically inflates prediction performance, whereas other forms of leakage have more minor effects" (per fetched summary). The two worst types correspond to L1b (feature selection) and L3 (subject) in LeakAudit's taxonomy, the two targeted by LeakAudit's severity sweeps. Small datasets make the effect of leakage larger.

## Limitations
Functional connectomes in general, not specific to Alzheimer's or OASIS. Leakage is present or absent per configuration rather than set by a continuous severity ρ, and there is no reference-set (difference-in-differences) corrected estimator like LeakAudit's §6.3.

## Relevance to LeakAudit
The closest non-Alzheimer's prior work to LeakAudit's six-type taxonomy, and a check that the taxonomy is consistent with the wider neuroimaging-ML leakage literature. Its finding that small datasets amplify leakage effects is relevant to the power limitation of the first run of `experiments/002-subject-wise-split/` on OASIS-1 disc 1 (21 working-set subjects, every CI containing zero; see decision 0005 for the expansion to the full release), and supports describing that limitation as an expected property of small-cohort leakage studies.

## Quotable lines
- "Data leakage via feature selection and repeated subjects drastically inflates prediction performance, whereas other forms of leakage have more minor effects" (per fetched summary; check against the published PDF before quoting).
