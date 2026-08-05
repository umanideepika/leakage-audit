# 002 — Results

**Commit:** `188c9b10044bbea88795470f8ddf4fa7a62288c6`
**Config:** `configs/experiment/002-subject-wise-split.yaml`
**Full table:** `outputs/002-subject-wise-split/tables/quantification.md`
**Metrics (machine-readable):** `outputs/002-subject-wise-split/metrics/quantification.csv`

## Headline numbers

| Severity | Seeds | Δ_inf (95% CI) | Equivalence (Δ_inf vs. SESOI=0.01) |
|---|---|---|---|
| 0.00 | 20/20 | 0.0000 [0.0000, 0.0000] | equivalent_to_zero |
| 0.25 | 20/20 | -0.0094 [-0.1482, 0.1137] | undecided |
| 0.50 | 20/20 | 0.0484 [-0.0806, 0.1645] | undecided |
| 0.75 | 20/20 | 0.0499 [-0.0733, 0.1754] | undecided |
| 1.00 | 20/20 | 0.0488 [-0.0730, 0.1823] | undecided |

All 100 trials (5 severities × 20 seeds) succeeded — the small-sample
per-trial failure path in `cell_runner.py` exists for a real reason (a
single-class test fold is possible on this cohort) but was not triggered on
this particular seed range.

## Reading this honestly

- The ρ = 0 row is an exact self-test, not a rounded near-zero: methodology
  §6.4's requirement that "ρ = 0 must reproduce the clean arm within noise"
  held with zero noise, because at ρ = 0 both arms are the same split.
- Every CI at ρ > 0 contains zero. The point estimates trend in the
  hypothesized direction and plateau around 0.05, but this cohort (21
  working-set subjects, 4 in `D_ref`) is too small to call that a confirmed
  effect rather than a plausible but unresolved one.
