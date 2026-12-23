# 003: Results

Cohort: full OASIS-1 release (188 working-set, 47 reference-set labelled subjects).

**Commit:** `d5a834c4e2fc18338e4ed0df982abc0cd9e3a452`
**Config:** `configs/experiment/003-yagis2021-reproduction.yaml`
**Full numeric outputs:** `outputs/003-yagis2021-reproduction/{metrics,tables,figures}/`

The committed `D_ref` partition splits the labelled subjects into 188
working-set subjects (1,504 slices) and 47 `D_ref` subjects (376 slices).

## 1. Reported performance vs. this reproduction

| | Subject-level (clean) | Slice-level (leaky) | Inflation |
|---|---|---|---|
| Yagis et al. 2021, OASIS (200 subjects, VGG16/ResNet-18, raw slice pixels) | n/a | n/a | **+30%** |
| This reproduction (235 subjects, logistic regression, 5 pixel statistics) | 0.5850 (SD 0.0441) | 0.6169 (SD 0.0221) | **+5.5%** |

Mean accuracy over 20 seeds. The leaky split scores higher on 15 of 20
seeds. Same direction as Yagis et al., smaller magnitude. The cohorts are of
similar size, so the gap is attributed to the much simpler classifier (see
`README.md`, "Deviations"). See `figures/accuracy_comparison.png`.

## 2. Detector output

| Dataset | Type | Detection rate | False positive rate | n undecidable |
|---|---|---|---|---|
| oasis1-yagis2021-slices | L3 | **1.00** | **0.00** | 0 |

Over the same 20 seeded (`random_split`, `grouped_split`) trials used for the
accuracy comparison, the structural detector flags every slice-level split
as leaky and every subject-level split as clean. It is the same unmodified
detector used on the acquisition-level task in `002-subject-wise-split/` and
in the L2/L3 baseline comparison (`outputs/baseline-comparison/`).

## 3. Δ_inf and Δ_deg

| Severity ρ | Δ_inf (95% CI, seeds) | Δ_inf (95% CI, subjects) | Equivalence (Δ_inf) |
|---|---|---|---|
| 0.00 | 0.0000 [0.0000, 0.0000] | [0.0000, 0.0000] | equivalent_to_zero |
| 0.25 | 0.0106 [-0.0373, 0.0485] | [-0.0348, 0.0510] | undecided |
| 0.50 | 0.0278 [-0.0060, 0.0598] | [-0.0074, 0.0633] | undecided |
| 0.75 | 0.0403 [0.0078, 0.0687] | [0.0054, 0.0748] | **detectably_nonzero** |
| 1.00 | 0.0305 [0.0005, 0.0626] | [-0.0040, 0.0688] | undecided |

| Severity ρ | Δ_deg (95% CI) | Δ_tot (95% CI) |
|---|---|---|
| 0.00 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| 0.25 | -0.0002 [-0.0072, 0.0074] | 0.0108 [-0.0364, 0.0508] |
| 0.50 | 0.0019 [-0.0058, 0.0086] | 0.0260 [-0.0066, 0.0566] |
| 0.75 | 0.0039 [-0.0059, 0.0126] | 0.0363 [0.0026, 0.0651] |
| 1.00 | 0.0003 [-0.0081, 0.0094] | 0.0303 [-0.0005, 0.0594] |

SESOI = 0.01 AUROC throughout. Equivalence uses the 90% interval against
±SESOI (see `docs/methodology.md`). The subject-level interval resamples the
235 labelled subjects (2,000 resamples). See
`figures/delta_inf_severity_sweep.png`.

- The ρ = 0 self-test passes exactly (every delta is 0.0000 with a
  zero-width interval), so the harness is not confounded.
- Δ_inf rises from 0.0106 at ρ = 0.25 to 0.0403 at ρ = 0.75. At ρ = 0.75 it
  is `detectably_nonzero`, and both the seed-level and subject-level 95%
  CIs exclude zero. At ρ = 1.0 the seed-level 95% CI [0.0005, 0.0626] just
  excludes zero, but the subject-level interval does not and the
  equivalence outcome is `undecided`.
- Δ_deg is `equivalent_to_zero` at ρ ∈ {0.25, 0.5, 1.0} and `undecided` at
  ρ = 0.75. Δ_tot follows Δ_inf.
- In `002-subject-wise-split/`, Δ_inf stays between −0.0085 and 0.0069 and
  is `undecided` at every ρ > 0. Here it reaches about 0.03 to 0.04 and is
  detectably nonzero at one severity.

## 4. Why this task resolves a signal 002 could not

`002-subject-wise-split/` uses 4 clinical scalars (Age/eTIV/nWBV/ASF) that
are identical across a subject's acquisitions, so leakage there only exposes
coarse, low-dimensional redundancy. Here the pixel features are computed per
slice. Two slices of the *same* subject, one in train and one in test, carry
more subject-specific signal (anatomy, positioning, scan-specific
intensity) for a simple classifier to exploit than four repeated scalars.
With the same dataset, subject population, estimator, and detector, the
difference between 002 and 003 points to the information content of the
feature representation, not to a limit of the method. The effect is still
small for a linear model; experiment 004 shows a larger effect for a
higher-capacity model.

## Conclusion

The structural detector and the DiD-based Δ_inf estimator both identify and
quantify the slice-level subject leakage that Yagis et al. 2021 report, on
the same dataset (OASIS-1) and in the same direction (leaky splitting
inflates performance). The magnitude is much smaller (+5.5% vs. +30%
accuracy; Δ_inf up to 0.0403 AUROC) and is resolved at one severity
(ρ = 0.75). The split logic matches Yagis et al.'s description and reuses
the existing split functions unmodified; the departures (model complexity,
metric, slicing choices) are listed in `README.md`.
