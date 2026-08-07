# 005 — Organic leakage validation (methodology §7.4)

## Why this experiment exists

Methodology §7.4 states, in terms that don't leave room for interpretation:

> "A detector validated only against its authors' own injections has been
> shown to work on the mechanism that generated it, and on nothing else...
> The claim that LeakAudit detects leakage in real studies is licensed
> **only** by organic cases."

Every result in `002-subject-wise-split/`, `003-yagis2021-reproduction/`,
and `004-multi-model-comparison/` is built on `injection.arms.construct_arms`
(M3) — synthetic, self-authored leakage. None of them license the claim
that LeakAudit detects *real* leakage. This experiment is the first case
against that bar.

## The organic case

**Yagis, E. et al., "Effect of data leakage in brain MRI classification
using 2D convolutional neural networks," *Scientific Reports* 11:22624
(2021).** https://doi.org/10.1038/s41598-021-01681-w. Verified against the
published text (`literature/notes/yagis-2021-brain-mri-leakage.md`),
independently of this project — the leakage was identified and documented
by Yagis et al., not by us, which is exactly what §7.4 requires ("a
citation to that independent identification").

Yagis et al. compare **slice-level** splitting ("all the slices have been
pooled together before CV, then split randomly into training and test
set") against **subject-level** splitting ("all the slices of a subject
have been placed either in the training set or in the test set"), and
report **+30% accuracy inflation on their OASIS cohort**.

## Reused, unmodified

- `reproductions.yagis2021.slice_dataset` (built for `003`): the real
  OASIS-1 slice-level dataset — 25 labeled subjects, 21 working-set / 4
  `D_ref` (the already-committed M4a partition), 8 sagittal slices per
  subject from each subject's raw `mpr-1` MRI volume.
- `splits.strategies.random_split` / `grouped_split` (M2) — the literal
  split mechanism Yagis et al. describe, word-for-word.
- `audits.validate_detector.run_detector_validation` and
  `audits.structural.audit_structural_split` (M2).
- `baselines.anomaly_threshold` (the earlier baselines milestone).
- `experiment.arm_scoring.score_arm` and `evaluation.reporting.build_report`
  (M6/M4b) — reused directly inside the new
  `organic_validation.organic_quantification` module, which feeds them
  `random_split`/`grouped_split` folds instead of `construct_arms` output.

**New code, none of it a framework change:**
`organic_validation.organic_quantification.run_organic_quantification` (a
new *combination* of existing M2/M6/M4b pieces — neither `score_arm` nor
`build_report` needed to change to accept a non-`construct_arms` fold) and
this experiment's CLI/config/figures.

## What is, and is not, organic evidence here

**Zero synthetic injection**, satisfying the task's own instruction and
§7.4's requirement, for:
- **Detection** (§2 below): both detectors run against literal
  `random_split`/`grouped_split` folds.
- **Accuracy** (§3 below): Yagis et al.'s own metric, under the same
  literal split mechanism.
- **Organic Δ_inf/Δ_deg/Δ_tot** (§4 below): computed via
  `run_organic_quantification`, which also only ever calls
  `random_split`/`grouped_split`.

**One necessary deviation, clearly separated, never pooled with the
above:** LeakAudit's DiD estimator has exactly one way to produce
Δ_inf/Δ_deg/Δ_tot — `run_quantification_cell`, built on `construct_arms`'s
severity-parameterized synthetic injection (M3). There is no way to obtain
a *second*, injection-free estimate of Δ through any other existing
LeakAudit machinery without writing a new estimator, which this task
forbids ("do not redesign the framework"). An injected reference point at
severity 1.0 is reported in §4 **for comparison only**, explicitly labeled
as not organic evidence, and kept in every table/figure as a visually and
textually distinct series so it cannot be mistaken for part of the §7.4
case.

## §7.3 (held-out threshold calibration)

`audit_structural_split` has no tunable parameter — it is a deterministic
group-crossing check — so "tune on a held-out subset" is vacuously
satisfied: there is nothing to tune. `baselines.anomaly_threshold` **does**
have a threshold (τ = 0.90), and it was hand-set in the earlier baselines
milestone for a *different* feature representation (OASIS clinical
variables), never tuned-and-held-out per §7.3 for this pixel-feature slice
task. Its organic result below is reported for completeness but is
explicitly **not** §7.3-compliant evidence — see the "§7.3" column in
Table 1.

## Status

complete

## Conclusion

See `RESULTS.md`.
