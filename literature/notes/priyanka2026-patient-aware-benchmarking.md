# A patient-aware benchmarking of CNN and transformer architectures for breast cancer histopathology classification

- **Citation key:** priyanka2026patientaware
- **Venue / Year:** Frontiers in Digital Health / 2026 (published May 8, 2026)
- **Link / DOI:** https://doi.org/10.3389/fdgth.2026.1752938

## Problem
Once patient-level leakage is removed from evaluation, do the performance differences between CNN and transformer architectures for histopathology classification survive?

## Approach
Evaluates nine architectures (six CNNs: ResNet50, MobileNetV2, VGG16, DenseNet121, Xception, EfficientNetB0; plus ConvNeXt and two transformers, Swin-Small and Swin-Base) under 5-fold **patient-aware** cross-validation, so no patient's images appear in both training and validation within a fold.

## Data & evaluation
BreaKHis: 7,909 histopathology images from 82 patients. Formal significance testing across architectures (paired t-tests, Wilcoxon signed-rank, Bonferroni-corrected) instead of a single best number per architecture.

## Findings
Ranking differences that look meaningful under naive (non-patient-aware) evaluation narrow or vanish under the patient-aware protocol with significance testing. The leaderboard order does not survive correcting the split.

## Limitations
One dataset (BreaKHis) and one domain (breast histopathology, not neuroimaging). 82 patients is a small cohort, though the multi-fold protocol partly compensates.

## Relevance to LeakAudit
The closest structural analog outside neuroimaging. It asks "does the leaderboard order survive a correct split?", the question behind LeakAudit's multi-model comparison (`experiments/004-multi-model-comparison/`), which extends the single-model analysis of `experiments/002-subject-wise-split/`.

## Quotable lines
- None captured beyond the fetched summary. Read the full text before quoting.
