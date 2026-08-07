# 003 — Results

Full numeric outputs: `outputs/003-yagis2021-reproduction/{metrics,tables,figures}/`.
Dataset: 25 labeled OASIS-1 subjects (13 non-demented, 12 demented), split
into 21 working-set subjects (168 slices) and 4 `D_ref` subjects (32 slices)
by the already-committed M4a partition.

## 1. Reported performance vs. this reproduction

| | Subject-level (clean) | Slice-level (leaky) | Inflation |
|---|---|---|---|
| Yagis et al. 2021, OASIS (200 subjects, VGG16/ResNet-18, raw slice pixels) | — | — | **+30%** |
| This reproduction (25 subjects, logistic regression, 5 pixel statistics) | 0.5700 (SD 0.1739) | 0.6397 (SD 0.0943) | **+12.2%** |

Same direction, smaller magnitude — consistent with the "necessary
deviations" in `README.md` (an 8x smaller cohort and a far simpler
classifier than Yagis et al. use). See `figures/accuracy_comparison.png`.

## 2. LeakAudit's detector output

| Dataset | Type | Detection rate | False positive rate | n undecidable |
|---|---|---|---|---|
| oasis1-yagis2021-slices | L3 | **1.00** | **0.00** | 0 |

Over the same 20 seeded (`random_split`, `grouped_split`) trials used for
the accuracy comparison, LeakAudit's own structural detector (M2) correctly
flags every slice-level split as leaky and every subject-level split as
clean — a perfect result, and the same detector, unmodified, that produced
this result on the acquisition-level task in `002-subject-wise-split/` and
in the L2/L3 baseline comparison (`outputs/baseline-comparison/`).

## 3. LeakAudit's Δ_inf and Δ_deg

| Severity ρ | Δ_inf (95% CI) | Δ_deg (95% CI) | Δ_tot (95% CI) |
|---|---|---|---|
| 0.00 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| 0.25 | 0.0859 [-0.0229, 0.2081] *(undecided)* | -0.0107 [-0.0490, 0.0125] | 0.0966 [-0.0132, 0.2198] |
| 0.50 | 0.1529 [0.0381, 0.2617] **(detectably nonzero)** | -0.0115 [-0.0435, 0.0128] | 0.1644 [0.0449, 0.2707] |
| 0.75 | 0.1424 [0.0326, 0.2575] **(detectably nonzero)** | 0.0052 [-0.0356, 0.0347] | 0.1371 [0.0341, 0.2355] |
| 1.00 | 0.1582 [0.0546, 0.2678] **(detectably nonzero)** | -0.0052 [-0.0482, 0.0276] | 0.1634 [0.0688, 0.2595] |

(SESOI = 0.01 AUROC throughout, methodology §6.6.) See
`figures/delta_inf_severity_sweep.png`.

- The ρ = 0 self-test passes exactly (every delta is 0.0000 with a
  zero-width interval) — the harness is not confounded.
- Unlike `002-subject-wise-split/` (Δ_inf ≈ 0.05, every CI at ρ > 0
  containing zero, equivalence `undecided` throughout), **this task's
  Δ_inf is detectably nonzero from ρ = 0.5 onward**: the 95% CI excludes
  zero at ρ ∈ {0.5, 0.75, 1.0}. At ρ = 1.0, Δ_inf = 0.158 [0.055, 0.268].
- Δ_deg stays indistinguishable from zero at every severity — this cohort
  cannot resolve a real-world degradation effect at this sample size (the
  same limitation `002-subject-wise-split/` already reported), so Δ_tot's
  significance is driven entirely by Δ_inf.

## 4. Why this task resolves a signal 002 could not

`002-subject-wise-split/` uses 4 clinical scalars (Age/eTIV/nWBV/ASF) that
are identical for every one of a subject's acquisitions — leakage there can
only help a model exploit coarse, low-dimensional redundancy. This
reproduction's pixel features are computed per slice: two slices of the
*same* subject, one in train and one in test, carry far more
subject-specific, exploitable signal (anatomy, positioning, scan-specific
intensity characteristics) for even a simple classifier to memorize than
four repeated scalars can. That LeakAudit resolves a real, CI-supported
Δ_inf here — on the same dataset, same subject population, same estimator,
same detector — is itself informative: it shows the earlier `undecided`
result was a property of *that* feature representation's information
content at this sample size, not a ceiling on what LeakAudit's methodology
can detect.

## Conclusion

Both LeakAudit's structural detector and its DiD-based Δ_inf estimator
correctly identify and quantify the same slice-level subject leakage
mechanism Yagis et al. 2021 report, on the same dataset (OASIS-1), in the
same direction they report (leaky splitting inflates performance), at a
smaller but real and statistically resolvable magnitude given this
project's much smaller cohort and simpler classifier. The reproduction is
faithful in mechanism (identical split logic to Yagis et al.'s description,
reused unmodified from M2) and honest about where it departs (model
complexity, sample size, metric) — see `README.md` for the itemized account.
