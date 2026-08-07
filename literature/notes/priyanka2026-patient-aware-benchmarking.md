# A patient-aware benchmarking of CNN and transformer architectures for breast cancer histopathology classification

- **Citation key:** priyanka2026patientaware
- **Venue / Year:** Frontiers in Digital Health / 2026 (published May 8, 2026)
- **Link / DOI:** https://doi.org/10.3389/fdgth.2026.1752938

## Problem
Once patient-level leakage is removed from the evaluation protocol, do the performance differences between competing CNN and transformer architectures for histopathology classification survive, or do they largely disappear?

## Approach
Evaluates nine architectures (six CNNs — ResNet50, MobileNetV2, VGG16, DenseNet121, Xception, EfficientNetB0 — plus ConvNeXt and two transformers, Swin-Small and Swin-Base) under a strict 5-fold **patient-aware** cross-validation protocol, explicitly ensuring no patient's images appear in both a training and validation fold within any fold.

## Data & evaluation
BreaKHis: 7,909 histopathology images from 82 patients. Formal statistical testing across architectures (paired t-tests, Wilcoxon signed-rank, Bonferroni-corrected) rather than reporting a single best-model number per architecture.

## Findings
Architecture ranking differences that appear meaningful under naive (non-patient-aware) evaluation substantially narrow or vanish once the patient-aware protocol and formal significance testing are applied — the "leaderboard order" is not robust to correcting the split.

## Limitations
A single dataset (BreaKHis) and domain (breast histopathology, not neuroimaging); n=82 patients is itself a small cohort, though the multi-fold protocol partially compensates.

## Relevance to LeakAudit
The closest structural analog to LeakAudit outside neuroimaging, and a genuinely useful template for a specific comparison LeakAudit does not yet make: "does the leaderboard order survive a correct split?" LeakAudit's own current pipeline evaluates exactly one model family (`models/classifier.py`, logistic regression only) in its one real experiment — Priyanka et al. demonstrates the payoff of testing several, and is the direct citation to justify LeakAudit's own peer-review-flagged limitation (single model family) once that gap is closed.

## Quotable lines
- (No verbatim quotes captured yet beyond the fetched summary — this note should be revisited with the PDF/HTML full text before any direct quotation is used in the manuscript.)
