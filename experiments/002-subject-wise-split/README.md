# 002: Subject-wise split (L3 group leakage)

Cohort: full OASIS-1 release (188 working-set, 47 reference-set labelled subjects).

## Hypothesis

From the directional predictions in `docs/methodology.md`: `Δ_inf > SESOI`
for L3. Letting a subject's records cross the train/test boundary inflates
the reported AUROC relative to what the same model achieves on `D_ref`. We
expect the inflation to grow with the injected severity ρ (dose-response)
and to vanish at ρ = 0 (the required self-test).

This could be wrong. The features are four subject-level clinical scalars,
and a linear model may have little subject-specific signal to exploit. In
that case the effect could be too small to separate from sampling noise,
and the correct result is `undecided`, not a confirmed null.

## Protocol

- **Dataset:** OASIS-1, restricted to subjects with both imaging (in the
  identity registry) and a non-null CDR label (in the clinical metadata):
  188 working-set and 47 `D_ref` subjects. See
  `src/leakaudit/experiment/oasis_l3_data.py` for the exact join.
- **Task:** binary classification, "any dementia" (CDR > 0) vs. none, from
  `Age`/`eTIV`/`nWBV`/`ASF`, the same framing as the logistic-regression
  baseline.
- **Reference set:** the committed `D_ref` partition
  (`data/processed/splits/oasis1/d_ref_partition.csv`), restricted to the
  labelled subjects. It is never reconstructed for this experiment.
- **Leakage type:** L3 (group leakage), the only type with a dataset that
  can host `D_ref` under this methodology. A request for L2 fails with an
  error.
- **Severity sweep:** ρ ∈ {0.0, 0.25, 0.5, 0.75, 1.0} (at least five levels,
  including ρ = 0).
- **Seeds:** 20 per severity, paired between the clean and leaky arm within
  each seed.
- **Model:** logistic regression, features standardized on the training
  fold only.
- **Metric:** AUROC, the primary metric for binary classification.
- **Uncertainty:** BCa 95% bootstrap intervals over seeds, plus a
  subject-level (group) bootstrap interval; equivalence tested against
  SESOI = 0.01 AUROC. See `docs/methodology.md`.
- **Config:** `configs/experiment/002-subject-wise-split.yaml`.

## Controls

Held fixed across severities and seeds: the dataset, the labelled-subject
restriction, the feature set, the model family and its hyperparameters, the
metric, `test_fraction` (0.2), and `D_ref`. Only the injected severity ρ and
the trial seed vary. Within a seed, the clean arm is always ρ = 0, built by
the same call and seed as the leaky arm, so the split procedure is the only
thing that differs.

## Status

complete

## Conclusion

The ρ = 0 self-test passed exactly (every delta = 0.0000, zero-width
interval), so the harness is not confounded. At ρ > 0, `Δ_inf` stays close
to zero (−0.0085 to 0.0069) with no trend in ρ. Every 95% CI, seed-level
and subject-level, contains zero, and the equivalence test reports
`undecided` at every non-zero severity: the intervals are too wide (about
±0.03 to ±0.05) to rule out an effect of 0.01 AUROC. With 188 working-set
subjects, logistic regression on subject-level clinical features shows no
detectable inflation. Experiment 004 shows that a higher-capacity model on
the same data does. See `RESULTS.md` and `outputs/002-subject-wise-split/`.
