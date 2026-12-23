# Effect of data leakage in brain MRI classification using 2D convolutional neural networks

- **Citation key:** yagis2021effect
- **Venue / Year:** Scientific Reports 11:22624 / 2021
- **Link / DOI:** https://doi.org/10.1038/s41598-021-01681-w, https://pmc.ncbi.nlm.nih.gov/articles/PMC8604922/

## Problem
How much does slice-level (record-wise) cross-validation of 3D MRI volumes, split into 2D slices before folding, inflate accuracy relative to subject-level (group-wise) splitting?

## Approach
VGG16 (two variants) and ResNet-18, trained by transfer learning on 2D slices from 3D MRI volumes, under two splitting regimes: slice-level (all slices pooled, then randomly split; leaky) and subject-level (all slices of a subject on one side; clean). A randomized-label control shows that on data with no true signal, slice-level splitting still gives ~96% "accuracy" versus ~50% (chance) under subject-level splitting. This isolates the leakage mechanism from any real classification signal.

## Data & evaluation
Four cohorts: OASIS (200 subjects), ADNI (200 subjects), PPMI (200 subjects) and a local Parkinson's dataset (Versilia, 34 subjects), plus OASIS-34 and OASIS-random variants. Metric: accuracy, before and after correcting the split.

## Findings
Accuracy inflation from slice-level vs subject-level splitting: **+30% on OASIS, +29% on ADNI, +48% on PPMI, +55% on the local Parkinson's dataset.** The randomized-label control confirms a pure splitting artifact: "In subject-level split, all the slices of a subject have been placed either in the training set or in the test set, avoiding any form of data leakage; in slice-level split, all the slices have been pooled together before CV, then split randomly into training and test set."

## Limitations
One mechanism (record-wise vs subject-wise split) at one, maximal severity. No continuous severity sweep and no uncertainty interval on the inflation estimates (no bootstrap CI on the 30%/29%/48%/55% figures). Results are specific to VGG16 and ResNet-18.

## Relevance to LeakAudit
The most directly comparable prior result, on the same dataset (OASIS). Their slice-level split is L3 (group/subject) leakage in LeakAudit's taxonomy, at a finer grain (slice within subject rather than acquisition within subject). They report +30% accuracy inflation on OASIS at maximal severity.

The first run of `experiments/002-subject-wise-split/` found Δ_inf ≈ +0.05 AUROC at severity 0.5–1.0 on OASIS, a much smaller effect, with a different metric (AUROC vs accuracy), a different representation (clinical variables vs raw MRI slices) and a much smaller cohort (21 working-set subjects vs 200). Possible explanations: (a) a smaller leakage effect at acquisition-level granularity with clinical features, (b) low power (CIs containing zero, equivalence undecided), or (c) a metric effect (accuracy and AUROC respond differently to class imbalance). `experiments/003-yagis2021-reproduction/` reproduces their slice-level protocol on OASIS inside LeakAudit's injection and estimator code to test whether the corrected Δ_inf (§6.3) recovers a comparable magnitude.

## Quotable lines
- "In subject-level split, all the slices of a subject have been placed either in the training set or in the test set, avoiding any form of data leakage; in slice-level split, all the slices have been pooled together before CV, then split randomly into training and test set." (Methods, per fetched text)
- Accuracy inflation: OASIS +30%, ADNI +29%, PPMI +48%, Versilia (local PD) +55% (Results, per fetched text; check the page against the PDF before quoting).
