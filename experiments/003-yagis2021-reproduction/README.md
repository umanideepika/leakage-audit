# 003 — Yagis et al. 2021 reproduction (L3 slice-level leakage)

## Source

Yagis, E. et al. "Effect of data leakage in brain MRI classification using
2D convolutional neural networks." *Scientific Reports* 11:22624 (2021).
https://doi.org/10.1038/s41598-021-01681-w. Verified against the published
text; see `literature/notes/yagis-2021-brain-mri-leakage.md`.

Yagis et al. train 2D CNNs (VGG16, ResNet-18) on slices extracted from 3D
MRI volumes, under two splitting regimes — **slice-level** ("all the slices
have been pooled together before CV, then split randomly into training and
test set") and **subject-level** ("all the slices of a subject have been
placed either in the training set or in the test set") — and report the
resulting accuracy inflation. On their OASIS cohort (200 subjects): **+30%**.
This is the single most directly comparable prior result to LeakAudit's own
methodology, on the same dataset LeakAudit itself uses.

## What this reproduces

The **mechanism** Yagis et al. describe, exactly: a record-pooled random
split (`splits.strategies.random_split`, M2) vs. a whole-subject-grouped
split (`splits.strategies.grouped_split`, M2), applied to 2D slices
extracted from this repository's own raw OASIS-1 MRI volumes
(`data/raw/oasis1/*/RAW/*_mpr-1_anon.img`), never previously decoded by any
existing LeakAudit module. New code was written only where no existing
capability could reach: an Analyze 7.5 volume reader
(`reproductions/yagis2021/analyze_format.py`) and a slice extractor
(`slice_extraction.py`). Everything downstream — the identity registry
(M1's `build_oasis_identity`), the pixel features (M5's
`extract_pixel_features`), the fit/score pipeline (M5's
`fit_pipeline`/`score_pipeline`), the injection and quantification machinery
(M3/M4/M6's `construct_arms`/`run_quantification_cell`), and the structural
detector (M2's `run_detector_validation`) — is reused **completely
unmodified**.

## Protocol

- **Dataset:** OASIS-1, restricted to the same 25 subjects
  `experiment/oasis_l3_data.py` already uses (imaging + a non-null CDR
  label), further restricted to subjects with an `mpr-1` raw acquisition on
  disk (all 25 have one). 13 non-demented, 12 demented.
- **Slice extraction:** each subject's `mpr-1` volume (256×256×128 voxels,
  1×1×1.25 mm) is sliced along its 128-element axis, which — confirmed
  visually during development — produces sagittal cross-sections. 8
  evenly-spaced slices per subject from index range [32, 96), chosen by
  inspecting per-slice mean intensity to exclude near-empty background at
  both extremes. Every subject contributes exactly 8 slices (200 slices
  total), so no subject's group size confounds the injected severity.
  Written to `data/interim/oasis1/yagis2021_slices/` as 8-bit PNGs.
- **Task:** binary classification, "any dementia" (CDR > 0) vs. none — the
  same label M6 uses. **Features:** M5's five pixel-intensity statistics
  (mean, std, p25/p50/p75) computed directly on each slice — see
  "Necessary deviations" below for why this substitutes for Yagis et al.'s
  fine-tuned VGG16/ResNet-18. **Model:** logistic regression (M5).
- **Split regimes for the accuracy comparison:** `random_split` (leaky,
  Yagis's "slice-level") vs. `grouped_split` (clean, Yagis's
  "subject-level"), both from M2, unmodified, 20 seeds.
- **Detector:** M2's `run_detector_validation`, unmodified, on the same two
  regimes.
- **Δ_inf / Δ_deg / Δ_tot:** M4/M6's difference-in-differences estimator
  against the already-committed `D_ref` partition (restricted to this
  slice-level registry via subject identity — see
  `slice_dataset.restrict_reference_set_by_subject`), computed via
  `construct_arms`'s severity-parameterized injection (M3) at ρ ∈
  {0.0, 0.25, 0.5, 0.75, 1.0}, 20 seeds each, paired within seed — see
  "Necessary deviations" for why this uses a different split mechanism than
  the accuracy comparison above.
- **Metric for Δ:** AUROC (methodology §6.7's primary metric), not
  accuracy — see "Necessary deviations."
- **Config:** `configs/experiment/003-yagis2021-reproduction.yaml`.

## Exact reproduction

- The **split mechanism** for the accuracy comparison: a literal
  record-pooled random split vs. a literal whole-subject-grouped split,
  word-for-word matching Yagis et al.'s Methods description, using M2's
  `random_split`/`grouped_split` unmodified.
- The **leakage type and grain**: subject-level group leakage (L3), at the
  finer, within-subject-image spatial grain Yagis et al. use (slice vs.
  acquisition), not LeakAudit's own established coarser grain
  (acquisition-vs-acquisition, `experiments/002-subject-wise-split/`).
- The **dataset**: the same OASIS-1 collection, same raw files.
- The **comparison structure**: performance under leaky vs. clean splitting,
  reported as an accuracy-inflation percentage, directly comparable in kind
  to Yagis et al.'s own reported figure.

## Necessary deviations

1. **Model family and features.** Yagis et al. fine-tune VGG16/ResNet-18 via
   transfer learning on raw slice pixels. This repository has no deep
   learning dependency (no PyTorch/TensorFlow; `pyproject.toml` lists only
   numpy/pandas/pillow/scipy/scikit-learn/matplotlib), and adding one for a
   single reproduction was judged disproportionate. This reproduction
   substitutes M5's existing pipeline: logistic regression on 5 crude
   pixel-intensity statistics per slice. Yagis et al.'s own randomized-label
   control is the reason this substitution is defensible rather than merely
   convenient: on data with **no true signal at all**, slice-level splitting
   alone still produced ~96% "accuracy" versus ~50% (chance) under
   subject-level splitting — meaning the inflation they measure is a
   property of the *split*, driven by a model's ability to exploit
   near-identical within-subject slices in both train and test, largely
   independent of architecture. A weaker classifier is expected to show the
   same *qualitative* effect at a smaller magnitude, not a different effect.
2. **Sample size.** 25 labeled subjects (21 working-set, 4 in `D_ref`) vs.
   Yagis et al.'s 200 OASIS subjects — an 8x smaller cohort, imposed by
   OASIS-1's actual size and this project's existing 25-subject
   registry/clinical-label restriction (`oasis_l3_data.py`), not chosen for
   this reproduction.
3. **Δ_inf/Δ_deg require a different split mechanism than the accuracy
   comparison.** LeakAudit's DiD estimator (M4) is only computable through
   `run_quantification_cell`, which is built on `construct_arms`'s
   severity-parameterized injection (M3), not the literal `random_split`
   used for the accuracy figure above. At severity 1.0, every eligible
   (multi-slice) subject group is deliberately crossed — the same
   qualitative effect as Yagis et al.'s pooled random split (every subject
   contributes to both folds) — but by a different, more constrained
   mechanism (a randomized within-group cut point per subject, guaranteeing
   every eligible subject appears on both sides, rather than an
   unconstrained per-slice coin flip that could occasionally leave a subject
   entirely on one side). The two mechanisms are closely related, not
   identical.
4. **Metric.** Δ_inf/Δ_deg/Δ_tot are computed on AUROC (methodology §6.7's
   primary metric for binary classification), not accuracy. `models.pipeline`
   only supports `{"auroc", "macro_f1"}`; adding accuracy as a third metric
   there for this one comparison was judged out of proportion, so the
   accuracy figure quoted against Yagis et al. is computed by a small,
   separate helper (`accuracy_scoring.py`) that never touches M5.
5. **Slicing axis and count.** Yagis et al. do not specify which anatomical
   plane they sliced or how many slices per subject. This reproduction
   documents its own choice (8 sagittal slices, index range [32, 96)) rather
   than guessing theirs.
6. **One acquisition per subject.** OASIS-1 ships 3-4 repeated raw MPRAGE
   acquisitions per session; only the first (`mpr-1`) is used, to keep one
   volume per subject — matching Yagis et al.'s implicit "one scan per
   subject" framing rather than introducing an additional, unrelated
   pooling ambiguity of our own.

## Limitations

- The accuracy-inflation **magnitude** is not expected to match Yagis et
  al.'s numbers, and does not: this reproduction measures **+12.2%**
  (0.570 → 0.640 accuracy) against their reported **+30%** on OASIS. Given
  deviations 1-2 above (a far simpler classifier, an 8x smaller cohort), a
  smaller magnitude is expected; the reproduction is a test of *direction
  and mechanism*, not of magnitude.
- Accuracy on this task is itself imprecise: 20-seed SD of 0.174 (clean) and
  0.094 (leaky) on a working set this small.
- `Δ_deg` is indistinguishable from zero at every severity (see
  `outputs/003-yagis2021-reproduction/metrics/quantification.csv`) —
  consistent with `experiments/002-subject-wise-split/`'s own finding that
  this cohort cannot resolve a real-world-accuracy-degradation effect at
  this sample size, not evidence that none exists.
- Slice extraction assumes every subject's `mpr-1` volume has the same
  orientation and field of view (no registration/normalization beyond
  per-slice intensity clipping) — OASIS-1's acquisitions are standardized
  enough in practice that no subject's slices needed to be skipped, but this
  was not independently verified against a ground-truth atlas.
- 5 crude pixel-intensity statistics carry far less information than raw
  slice pixels would; a stronger feature representation could plausibly
  narrow the magnitude gap versus Yagis et al. without changing the
  direction of the finding.

## Status

complete

## Conclusion

See `RESULTS.md`.
