# 005: Organic leakage validation

Cohort: full OASIS-1 release (188 working-set, 47 reference-set labelled subjects).

## Why this experiment exists

The organic-validation rule in `docs/methodology.md` states:

> "A detector validated only on its authors' own injections has been shown
> to work on the mechanism that generated them and nothing else. [...] The
> claim that LeakAudit detects leakage in real studies is supported **only**
> by organic cases."

Every result in `002-subject-wise-split/`, `003-yagis2021-reproduction/`,
and `004-multi-model-comparison/` is built on `injection.arms.construct_arms`,
that is, synthetic leakage we authored. None of them supports the claim that
LeakAudit detects *real* leakage. This experiment is the first organic case.

## The organic case

**Yagis, E. et al., "Effect of data leakage in brain MRI classification
using 2D convolutional neural networks," *Scientific Reports* 11:22624
(2021).** https://doi.org/10.1038/s41598-021-01681-w. Checked against the
published text (`literature/notes/yagis-2021-brain-mri-leakage.md`). The
leakage was identified and documented by Yagis et al., not by us, as the
methodology requires (a citation to that independent identification).

Yagis et al. compare **slice-level** splitting ("all the slices have been
pooled together before CV, then split randomly into training and test set")
with **subject-level** splitting ("all the slices of a subject have been
placed either in the training set or in the test set"), and report **+30%
accuracy inflation on their OASIS cohort**.

## Reused, unmodified

- `reproductions.yagis2021.slice_dataset` (built for 003): the OASIS-1
  slice-level dataset. 188 working-set / 47 `D_ref` labelled subjects (the
  committed `D_ref` partition), 8 sagittal slices per subject from each
  subject's raw `mpr-1` MRI volume.
- `splits.strategies.random_split` / `grouped_split`: the split mechanism
  Yagis et al. describe.
- `audits.validate_detector.run_detector_validation` and
  `audits.structural.audit_structural_split`.
- `baselines.anomaly_threshold`.
- `experiment.arm_scoring.score_arm` and `evaluation.reporting.build_report`,
  reused inside the new `organic_validation.organic_quantification` module,
  which feeds them `random_split`/`grouped_split` folds instead of
  `construct_arms` output.

**New code (no framework change):**
`organic_validation.organic_quantification.run_organic_quantification`, a
new combination of existing pieces (neither `score_arm` nor `build_report`
had to change to accept a non-`construct_arms` fold), plus this
experiment's CLI, config, and figures.

## What counts as organic evidence here

**No synthetic injection** is used for:
- **Detection** (`RESULTS.md`, section 1): both detectors run on plain
  `random_split`/`grouped_split` folds.
- **Accuracy** (`RESULTS.md`, section 2): Yagis et al.'s own metric, under
  the same split mechanism.
- **Organic Δ_inf/Δ_deg/Δ_tot** (`RESULTS.md`, section 3): computed with
  `run_organic_quantification`, which only calls
  `random_split`/`grouped_split`.

**One deviation, kept separate and never pooled with the above:** the
standard path to Δ_inf/Δ_deg/Δ_tot is `run_quantification_cell`, built on
`construct_arms`'s severity-parameterized synthetic injection. An injected
reference point at severity 1.0 is reported in `RESULTS.md` section 3 **for
comparison only**, labelled as not organic evidence, and shown as a distinct
series in every table and figure.

## Held-out threshold calibration

The methodology requires detector thresholds to be tuned on held-out data.
`audit_structural_split` has no tunable parameter (it is a deterministic
group-crossing check), so this is satisfied trivially.
`baselines.anomaly_threshold` **does** have a threshold (τ = 0.90). It was
hand-set for a *different* feature representation (OASIS clinical
variables) and was never tuned on held-out data for this pixel-feature slice
task. Its organic result is reported for completeness but is **not**
evidence under that rule; see the "Held-out tuning" column in the
`RESULTS.md` section 1 table.

## Status

complete

## Conclusion

See `RESULTS.md`.
