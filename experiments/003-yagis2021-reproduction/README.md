# 003: Yagis et al. 2021 reproduction (L3 slice-level leakage)

Cohort: full OASIS-1 release (188 working-set, 47 reference-set labelled subjects).

## Source

Yagis, E. et al. "Effect of data leakage in brain MRI classification using
2D convolutional neural networks." *Scientific Reports* 11:22624 (2021).
https://doi.org/10.1038/s41598-021-01681-w. Checked against the published
text; see `literature/notes/yagis-2021-brain-mri-leakage.md`.

Yagis et al. train 2D CNNs (VGG16, ResNet-18) on slices extracted from 3D
MRI volumes under two splitting regimes: **slice-level** ("all the slices
have been pooled together before CV, then split randomly into training and
test set") and **subject-level** ("all the slices of a subject have been
placed either in the training set or in the test set"). On their OASIS
cohort (200 subjects) they report **+30%** accuracy inflation. It is the
closest prior result to this project's methodology, on the same dataset.

## What this reproduces

The mechanism Yagis et al. describe: a record-pooled random split
(`splits.strategies.random_split`) vs. a whole-subject-grouped split
(`splits.strategies.grouped_split`), applied to 2D slices extracted from
this repository's raw OASIS-1 MRI volumes
(`data/raw/oasis1/*/RAW/*_mpr-1_anon.img`), which no earlier module had
decoded. New code was written only where needed: an Analyze 7.5 volume
reader (`reproductions/yagis2021/analyze_format.py`) and a slice extractor
(`slice_extraction.py`). Everything downstream is reused unmodified: the
identity registry (`build_oasis_identity`), the pixel features
(`extract_pixel_features`), the fit/score pipeline
(`fit_pipeline`/`score_pipeline`), the injection and quantification code
(`construct_arms`/`run_quantification_cell`), and the structural detector
(`run_detector_validation`).

## Protocol

- **Dataset:** OASIS-1, restricted to the same labelled subjects used by
  `experiment/oasis_l3_data.py` (imaging + a non-null CDR label), and
  further to subjects with an `mpr-1` raw acquisition on disk (none were
  skipped): 188 working-set and 47 `D_ref` subjects.
- **Slice extraction:** each subject's `mpr-1` volume (256×256×128 voxels,
  1×1×1.25 mm) is sliced along its 128-element axis, which (checked
  visually) gives sagittal cross-sections. 8 evenly spaced slices per
  subject from index range [32, 96), chosen from per-slice mean intensity
  to exclude near-empty background at both ends. Every subject contributes
  exactly 8 slices (1,504 working-set and 376 `D_ref` slices), so group
  size does not confound the injected severity. Written to `data/interim/oasis1/yagis2021_slices/` as
  8-bit PNGs.
- **Task:** binary classification, "any dementia" (CDR > 0) vs. none, the
  same label as 002. **Features:** five pixel-intensity statistics (mean,
  std, p25/p50/p75) computed on each slice; see "Deviations" for why this
  replaces Yagis et al.'s fine-tuned VGG16/ResNet-18. **Model:** logistic
  regression.
- **Split regimes for the accuracy comparison:** `random_split` (leaky,
  Yagis's "slice-level") vs. `grouped_split` (clean, Yagis's
  "subject-level"), unmodified, 20 seeds.
- **Detector:** `run_detector_validation`, unmodified, on the same two
  regimes.
- **Δ_inf / Δ_deg / Δ_tot:** the difference-in-differences estimator
  against the committed `D_ref` partition (restricted to this slice-level
  registry by subject identity; see
  `slice_dataset.restrict_reference_set_by_subject`), computed with
  `construct_arms`'s severity-parameterized injection at ρ ∈
  {0.0, 0.25, 0.5, 0.75, 1.0}, 20 seeds each, paired within seed. This uses
  a different split mechanism from the accuracy comparison; see
  "Deviations".
- **Metric for Δ:** AUROC (the primary metric in `docs/methodology.md`),
  not accuracy; see "Deviations".
- **Config:** `configs/experiment/003-yagis2021-reproduction.yaml`.

## What matches the original

- The **split mechanism** for the accuracy comparison: a record-pooled
  random split vs. a whole-subject-grouped split, matching Yagis et al.'s
  Methods description, using `random_split`/`grouped_split` unmodified.
- The **leakage type and grain**: subject-level group leakage (L3) at the
  within-subject slice grain Yagis et al. use, not the coarser
  acquisition-vs-acquisition grain of `experiments/002-subject-wise-split/`.
- The **dataset**: the same OASIS-1 collection and raw files.
- The **comparison**: performance under leaky vs. clean splitting, reported
  as an accuracy-inflation percentage, comparable in kind to Yagis et al.'s
  figure.

## Deviations

1. **Model family and features.** Yagis et al. fine-tune VGG16/ResNet-18 on
   raw slice pixels. This reproduction uses only the core dependencies
   (numpy/pandas/pillow/scipy/scikit-learn/matplotlib); PyTorch is an
   optional extra used by the later CNN experiments (007 onward). It
   substitutes the existing pipeline: logistic regression on 5 pixel-intensity
   statistics per slice. Yagis et al.'s randomized-label control is what
   makes this substitution defensible: on data with **no true signal**,
   slice-level splitting still produced ~96% "accuracy" vs. ~50% (chance)
   under subject-level splitting. The inflation is a property of the
   *split*, driven by a model's ability to exploit near-identical
   within-subject slices in train and test, and largely independent of
   architecture. A weaker classifier should show the same *qualitative*
   effect at a smaller magnitude.
2. **Sample size.** 235 labelled subjects (188 working-set, 47 in `D_ref`)
   vs. Yagis et al.'s 200 OASIS subjects. The cohort sizes are comparable,
   so cohort size does not explain a magnitude gap. The cohort follows from
   the registry/clinical-label restriction in `oasis_l3_data.py`, not a
   choice made for this reproduction.
3. **Δ_inf/Δ_deg use a different split mechanism from the accuracy
   comparison.** The DiD estimator is only computable through
   `run_quantification_cell`, which is built on `construct_arms`'s
   severity-parameterized injection, not the plain `random_split` used for
   the accuracy figure. At severity 1.0 every eligible (multi-slice)
   subject group is crossed, the same qualitative effect as Yagis et al.'s
   pooled random split (every subject contributes to both folds). The
   mechanism is more constrained: a randomized within-group cut point per
   subject guarantees every eligible subject appears on both sides, whereas
   an unconstrained per-slice coin flip can occasionally leave a subject
   entirely on one side. The two are closely related, not identical.
4. **Metric.** Δ_inf/Δ_deg/Δ_tot are computed on AUROC (the primary metric
   for binary classification in `docs/methodology.md`), not accuracy.
   `models.pipeline` supports only `{"auroc", "macro_f1"}`, so the accuracy
   figure compared against Yagis et al. comes from a small separate helper
   (`accuracy_scoring.py`) that does not touch the pipeline.
5. **Slicing axis and count.** Yagis et al. do not state which anatomical
   plane they sliced or how many slices per subject. This reproduction
   documents its own choice (8 sagittal slices, index range [32, 96)).
6. **One acquisition per subject.** OASIS-1 ships 3-4 repeated raw MPRAGE
   acquisitions per session. Only the first (`mpr-1`) is used, giving one
   volume per subject, which matches Yagis et al.'s implicit "one scan per
   subject" setup and avoids adding a second pooling ambiguity.

## Limitations

- The accuracy-inflation **magnitude** was not expected to match Yagis et
  al., and does not: **+5.5%** here (0.5850 → 0.6169 accuracy) vs. their
  **+30%** on OASIS. The cohorts are of similar size, so the gap is
  attributed to deviation 1 (a linear classifier on 5 pixel statistics
  instead of a fine-tuned CNN on raw pixels). The reproduction tests
  *direction and mechanism*, not magnitude. Experiment 007 tests the CNN
  setting.
- Accuracy varies across seeds: 20-seed SD of 0.0441 (clean) and 0.0221
  (leaky). The leaky split scores higher than the clean split on 15 of 20
  seeds.
- `Δ_deg` is `equivalent_to_zero` at ρ ∈ {0.25, 0.5, 1.0} and `undecided`
  at ρ = 0.75 (see
  `outputs/003-yagis2021-reproduction/metrics/quantification.csv`).
- Slice extraction assumes every `mpr-1` volume has the same orientation and
  field of view (no registration or normalization beyond per-slice
  intensity clipping). OASIS-1 acquisitions are standardized enough that no
  subject's slices had to be skipped, but this was not checked against a
  ground-truth atlas.
- 5 pixel-intensity statistics carry much less information than raw slice
  pixels. A stronger feature representation could narrow the magnitude gap
  to Yagis et al. without changing the direction of the finding.

## Status

complete

## Conclusion

See `RESULTS.md`.
