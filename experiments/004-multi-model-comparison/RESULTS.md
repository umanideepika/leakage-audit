# 004: Results

Cohort: full OASIS-1 release (188 working-set, 47 reference-set labelled subjects).

**Commit:** `d5a834c4e2fc18338e4ed0df982abc0cd9e3a452`
**Config:** `configs/experiment/004-multi-model-comparison.yaml`
**Full numeric outputs:** `outputs/004-multi-model-comparison/{metrics,tables,figures}/`

Dataset, splits and `D_ref` are identical to `002-subject-wise-split/`.

## 1. Detection results (model-independent)

| Dataset | Type | Detection rate | False positive rate | n undecidable |
|---|---|---|---|---|
| oasis1 | L3 | **1.00** | **0.00** | 0 |

Computed once. `audit_structural_split` decides from `group_id` alone and
never fits a model, so the result is identical for all three model families
by construction. Only the quantification layer (Δ_inf/Δ_deg/Δ_tot) depends
on the model.

## 2. Δ_inf by model, all severities

| Model | Severity | Δ_inf (95% CI, seeds) | Δ_inf (95% CI, subjects) | Equivalence (Δ_inf) |
|---|---|---|---|---|
| logistic_regression | 0.00 | 0.0000 [0.0000, 0.0000] | [0.0000, 0.0000] | equivalent_to_zero |
| logistic_regression | 0.25 | -0.0085 [-0.0544, 0.0411] | [-0.0466, 0.0320] | undecided |
| logistic_regression | 0.50 | 0.0069 [-0.0339, 0.0458] | [-0.0279, 0.0414] | undecided |
| logistic_regression | 0.75 | 0.0068 [-0.0249, 0.0370] | [-0.0262, 0.0401] | undecided |
| logistic_regression | 1.00 | 0.0021 [-0.0284, 0.0283] | [-0.0288, 0.0329] | undecided |
| linear_svm | 0.00 | 0.0000 [0.0000, 0.0000] | [0.0000, 0.0000] | equivalent_to_zero |
| linear_svm | 0.25 | -0.0079 [-0.0532, 0.0421] | [-0.0454, 0.0322] | undecided |
| linear_svm | 0.50 | 0.0062 [-0.0357, 0.0453] | [-0.0304, 0.0417] | undecided |
| linear_svm | 0.75 | 0.0068 [-0.0237, 0.0382] | [-0.0272, 0.0400] | undecided |
| linear_svm | 1.00 | 0.0056 [-0.0262, 0.0318] | [-0.0251, 0.0365] | undecided |
| random_forest | 0.00 | 0.0000 [0.0000, 0.0000] | [0.0000, 0.0000] | equivalent_to_zero |
| random_forest | 0.25 | **0.2093 [0.1710, 0.2522]** | [0.1501, 0.2755] | **detectably_nonzero** |
| random_forest | 0.50 | **0.2550 [0.2236, 0.2931]** | [0.1903, 0.3391] | **detectably_nonzero** |
| random_forest | 0.75 | **0.2568 [0.2287, 0.2944]** | [0.1922, 0.3406] | **detectably_nonzero** |
| random_forest | 1.00 | **0.2559 [0.2272, 0.2926]** | [0.1891, 0.3383] | **detectably_nonzero** |

## 3. Δ_deg and Δ_tot by model

| Model | Severity | Δ_deg (95% CI) | Δ_tot (95% CI) |
|---|---|---|---|
| logistic_regression | 0.25 | 0.0048 [-0.0011, 0.0120] | -0.0133 [-0.0599, 0.0367] |
| logistic_regression | 0.50 | -0.0044 [-0.0120, 0.0034] | 0.0113 [-0.0267, 0.0484] |
| logistic_regression | 0.75 | 0.0003 [-0.0088, 0.0105] | 0.0065 [-0.0271, 0.0368] |
| logistic_regression | 1.00 | -0.0076 [-0.0170, 0.0017] | 0.0098 [-0.0213, 0.0382] |
| linear_svm | 0.25 | 0.0037 [-0.0035, 0.0105] | -0.0115 [-0.0583, 0.0389] |
| linear_svm | 0.50 | -0.0066 [-0.0149, 0.0005] | 0.0128 [-0.0260, 0.0501] |
| linear_svm | 0.75 | -0.0009 [-0.0090, 0.0090] | 0.0077 [-0.0264, 0.0387] |
| linear_svm | 1.00 | -0.0066 [-0.0152, 0.0025] | 0.0122 [-0.0199, 0.0410] |
| random_forest | 0.25 | -0.0084 [-0.0292, 0.0121] | 0.2178 [0.1755, 0.2661] |
| random_forest | 0.50 | -0.0171 [-0.0374, -0.0021] | 0.2722 [0.2396, 0.3131] |
| random_forest | 0.75 | -0.0153 [-0.0348, 0.0020] | 0.2722 [0.2396, 0.3131] |
| random_forest | 1.00 | -0.0162 [-0.0357, -0.0005] | 0.2722 [0.2396, 0.3131] |

All deltas are 0.0000 with zero-width intervals at ρ = 0 for every model.
SESOI = 0.01 AUROC. Equivalence uses the 90% interval against ±SESOI (see
`docs/methodology.md`). The subject-level interval resamples the 235
labelled subjects (2,000 resamples). Bold = `detectably_nonzero`. See
`figures/delta_inf_by_model.png` and `figures/delta_comparison_severity1.png`.

## 4. Runtime

| Model | Seconds per seed (fit + score, both arms) | Seconds per severity (20 seeds) | Relative to logistic regression |
|---|---|---|---|
| logistic_regression | 0.016–0.018 | 0.32–0.35 | 1x |
| linear_svm | 0.026–0.028 | 0.53–0.56 | about 1.6x |
| random_forest | 0.328–0.340 | 6.56–6.81 | about 20x |

From `metrics/runtime.csv`. See `figures/runtime_by_model.png`.

## 5. Does model choice change the conclusion?

Yes.

**The two linear models agree.** Logistic regression and linear SVM give
Δ_inf between −0.0085 and 0.0069 at every ρ > 0, with every seed-level and
subject-level 95% CI containing zero and every equivalence outcome
`undecided`. The logistic-regression rows reproduce
`002-subject-wise-split/` exactly. The linear SVM, which uses
`CalibratedClassifierCV(LinearSVC, cv=3, sigmoid)` to obtain probabilities,
tracks logistic regression closely at this cohort size; there is no sign
instability.

**Random forest shows large, detectable inflation.** Its Δ_inf is
`detectably_nonzero` at every ρ > 0: 0.2093 [0.1710, 0.2522] at ρ = 0.25
and between 0.2550 and 0.2568 at ρ ≥ 0.5, with subject-level intervals that
also exclude zero. On the same dataset, splits, features and `D_ref`, a
model that can memorize subjects is inflated by about 0.21 to 0.26 AUROC,
while linear models barely move. This is a capacity effect: the Δ_inf
estimates vary across severities and Δ_deg is small (−0.0171 to −0.0084),
so Δ_inf is not pinned by a saturated `D_ref` score.

Random forest's Δ_deg is slightly negative (the leaky arm scores slightly
higher on `D_ref` than the clean arm); its seed-level CI excludes zero at
ρ = 0.5 and 1.0, but the equivalence outcome is `undecided` at every ρ > 0.
Δ_tot is identical (0.2722) at ρ ≥ 0.5.

**Runtime does not track leakage sensitivity in a simple way.** Random
forest is about 20x slower than logistic regression and is the only model
with detectable inflation; linear SVM is about 1.6x slower and behaves like
logistic regression.

## Conclusion

Detection is model-invariant (the structural detector never fits a model).
Quantification is not. On the same dataset, splits, and `D_ref`, the linear
models show no detectable inflation at any severity, while random forest
shows Δ_inf of about 0.21 to 0.26, `detectably_nonzero` at every ρ > 0. Any
single-model quantification result from this framework, including the
logistic-regression result in `002-subject-wise-split/`, should be read as
conditional on model family, not as a property of the leakage type.
