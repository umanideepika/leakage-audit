# Effect of data leakage in brain MRI classification using 2D convolutional neural networks

- **Citation key:** yagis2021effect
- **Venue / Year:** Scientific Reports 11:22624 / 2021
- **Link / DOI:** https://doi.org/10.1038/s41598-021-01681-w — https://pmc.ncbi.nlm.nih.gov/articles/PMC8604922/

## Problem
How much does slice-level (record-wise) cross-validation of 3D MRI volumes, split into 2D slices before folding, inflate reported accuracy relative to subject-level (group-wise) splitting?

## Approach
Trains VGG16 (two variants) and ResNet-18 via transfer learning on 2D slices from 3D MRI volumes, under two splitting regimes: slice-level (all slices pooled, then randomly split — leaky) and subject-level (every slice of a subject on one side only — clean). Includes a randomized-label control: on data with no true signal, slice-level splitting still produces ~96% "accuracy" versus ~50% (chance) under subject-level splitting — a positive control isolating the leakage mechanism itself, independent of any real classification signal.

## Data & evaluation
Four cohorts: OASIS (200 subjects), ADNI (200 subjects), PPMI (200 subjects), and a local Parkinson's dataset (Versilia, 34 subjects), plus OASIS-34 and OASIS-random variants. Metric: classification accuracy, before/after correcting the split.

## Findings
Accuracy inflation from slice-level vs. subject-level splitting: **+30% on OASIS, +29% on ADNI, +48% on PPMI, +55% on the local Parkinson's dataset.** The randomized-label control confirms this is a pure splitting artifact: "In subject-level split, all the slices of a subject have been placed either in the training set or in the test set, avoiding any form of data leakage; in slice-level split, all the slices have been pooled together before CV, then split randomly into training and test set."

## Limitations
A single injected mechanism (record-wise vs. subject-wise split) at a single, maximal severity — the paper does not sweep a continuous severity parameter or report an uncertainty interval on the inflation estimate itself (no bootstrap CI on the 30%/29%/48%/55% figures). Findings are architecture-specific (VGG16, ResNet-18); not tested against other model families.

## Relevance to LeakAudit
**The single most directly comparable prior result to LeakAudit's own methodology**, and on the same dataset: OASIS. Yagis et al. measure L3-equivalent leakage (their "slice-level split" is LeakAudit's group/subject leakage, just at a finer spatial grain — slice-within-subject rather than acquisition-within-subject) and find +30% accuracy inflation on OASIS at maximal severity. LeakAudit's own real run (`experiments/002-subject-wise-split/`) found Δ_inf ≈ +0.05 AUROC at severity 0.5–1.0 on OASIS — a much smaller effect, on a different metric (AUROC vs. accuracy), a different feature representation (clinical variables vs. raw MRI slices), and a far smaller cohort (21 working-set subjects vs. Yagis et al.'s 200).

This is an important point of tension to resolve, not paper over: it is not yet established whether LeakAudit's smaller measured effect reflects (a) a genuinely smaller leakage effect at the acquisition-level granularity and clinical-feature representation LeakAudit currently uses, (b) the severe power limitation already flagged in LeakAudit's own experiment README (CIs containing zero, equivalence "undecided"), or (c) a metric artifact (accuracy vs. AUROC respond differently to class imbalance). Reproducing Yagis et al.'s slice-level accuracy protocol directly on OASIS, inside LeakAudit's own injection/estimator machinery, would be a strong, close, and citable validation target for a revised submission — it directly tests whether LeakAudit's DiD-corrected Δ_inf recovers a comparable magnitude to Yagis et al.'s naive inflation estimate once LeakAudit's own instrument-offset correction (§6.3) is accounted for.

## Quotable lines
- "In subject-level split, all the slices of a subject have been placed either in the training set or in the test set, avoiding any form of data leakage; in slice-level split, all the slices have been pooled together before CV, then split randomly into training and test set." (Methods, per fetched text)
- Accuracy inflation: OASIS +30%, ADNI +29%, PPMI +48%, Versilia (local PD) +55% (Results, per fetched text — verify exact page against PDF before quoting in the manuscript).
