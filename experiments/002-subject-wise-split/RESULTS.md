# 002: Results

Cohort: full OASIS-1 release (188 working-set, 47 reference-set labelled subjects).

**Commit:** `d5a834c4e2fc18338e4ed0df982abc0cd9e3a452`
**Config:** `configs/experiment/002-subject-wise-split.yaml`
**Full table:** `outputs/002-subject-wise-split/tables/quantification.md`
**Metrics (machine-readable):** `outputs/002-subject-wise-split/metrics/quantification.csv`

## Headline numbers

| Severity | Seeds | Δ_inf (95% CI, seeds) | Δ_inf (95% CI, subjects) | Equivalence (Δ_inf vs. SESOI=0.01) |
|---|---|---|---|---|
| 0.00 | 20/20 | 0.0000 [0.0000, 0.0000] | [0.0000, 0.0000] | equivalent_to_zero |
| 0.25 | 20/20 | -0.0085 [-0.0544, 0.0411] | [-0.0466, 0.0320] | undecided |
| 0.50 | 20/20 | 0.0069 [-0.0339, 0.0458] | [-0.0279, 0.0414] | undecided |
| 0.75 | 20/20 | 0.0068 [-0.0249, 0.0370] | [-0.0262, 0.0401] | undecided |
| 1.00 | 20/20 | 0.0021 [-0.0284, 0.0283] | [-0.0288, 0.0329] | undecided |

| Severity | Δ_deg (95% CI) | Δ_tot (95% CI) |
|---|---|---|
| 0.00 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| 0.25 | 0.0048 [-0.0011, 0.0120] | -0.0133 [-0.0599, 0.0367] |
| 0.50 | -0.0044 [-0.0120, 0.0034] | 0.0113 [-0.0267, 0.0484] |
| 0.75 | 0.0003 [-0.0088, 0.0105] | 0.0065 [-0.0271, 0.0368] |
| 1.00 | -0.0076 [-0.0170, 0.0017] | 0.0098 [-0.0213, 0.0382] |

All 100 trials (5 severities × 20 seeds) succeeded. The subject-level
interval resamples the 235 labelled subjects (2,000 resamples). Equivalence
uses the 90% interval against ±SESOI (see `docs/methodology.md`).

## Interpretation

- The ρ = 0 row is an exact self-test, not a rounded near-zero. At ρ = 0
  both arms are the same split, so every delta is zero with no noise.
- At ρ > 0, the Δ_inf point estimates lie between −0.0085 and 0.0069 and do
  not increase with ρ. Every seed-level and subject-level 95% CI contains
  zero. The outcome is `undecided`, not `equivalent_to_zero`: the intervals
  are wider than ±0.01, so an effect at the SESOI cannot be ruled out.
- Δ_deg is `equivalent_to_zero` at ρ = 0.75 and `undecided` elsewhere.
  At ρ = 1.0 the subject-level Δ_deg interval [-0.0224, -0.0008] excludes
  zero while the seed-level interval does not; the effect is below the
  SESOI in either case.
- Subject-level leakage barely moves a linear model on four subject-level
  clinical scalars. Experiment 004 repeats this setup with a random forest,
  which shows Δ_inf of about 0.21 to 0.26.
