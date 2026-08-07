# 004 — Results

Full numeric outputs: `outputs/004-multi-model-comparison/{metrics,tables,figures}/`.
Dataset: OASIS-1, 21 working-set subjects (78 records), 4 `D_ref` subjects
(16 records) — identical to `002-subject-wise-split/`.

## 1. Detection results (model-independent)

| Dataset | Type | Detection rate | False positive rate | n undecidable |
|---|---|---|---|---|
| oasis1 | L3 | **1.00** | **0.00** | 0 |

Computed once: `audit_structural_split` (M2) verdicts a split from
`group_id` alone and never fits a model, so this result is identical for
all three model families by construction, not by coincidence. **This is
itself the first finding**: LeakAudit's structural detection layer is
provably invariant to model choice. Only the *quantification* layer
(Δ_inf/Δ_deg/Δ_tot) depends on which model was fit.

## 2. Δ_inf / Δ_deg / Δ_tot by model, all severities

| Model | Severity | Δ_inf (95% CI) | Δ_deg (95% CI) | Δ_tot (95% CI) |
|---|---|---|---|---|
| logistic_regression | 0.00 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| logistic_regression | 0.25 | -0.0094 [-0.1482, 0.1137] | 0.0000 [-0.0500, 0.0500] | -0.0094 [-0.1491, 0.1217] |
| logistic_regression | 0.50 | 0.0484 [-0.0806, 0.1645] | 0.0167 [0.0000, 0.0833] | 0.0318 [-0.0905, 0.1433] |
| logistic_regression | 0.75 | 0.0499 [-0.0733, 0.1754] | 0.0167 [0.0000, 0.0833] | 0.0332 [-0.0831, 0.1513] |
| logistic_regression | 1.00 | 0.0488 [-0.0730, 0.1823] | 0.0167 [0.0000, 0.0833] | 0.0322 [-0.0818, 0.1646] |
| linear_svm | 0.00 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| linear_svm | 0.25 | -0.0352 [-0.4384, 0.2784] | 0.1000 [-0.1667, 0.3500] | -0.1352 [-0.3026, 0.0092] |
| linear_svm | 0.50 | **-0.4841 [-0.8707, -0.0998]** | -0.2500 [-0.5000, -0.0167] | -0.2341 [-0.4189, -0.0466] |
| linear_svm | 0.75 | -0.0572 [-0.3851, 0.3177] | 0.0667 [-0.1833, 0.3167] | -0.1239 [-0.2490, 0.0360] |
| linear_svm | 1.00 | -0.2084 [-0.5757, 0.1780] | -0.0333 [-0.3167, 0.2500] | -0.1751 [-0.2904, -0.0213] |
| random_forest | 0.00 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| random_forest | 0.25 | 0.0542 [-0.0472, 0.1579] | -0.0333 [-0.1667, 0.0000] | 0.0875 [-0.0248, 0.2030] |
| random_forest | 0.50 | **0.2041 [0.1128, 0.3014]** | -0.0333 [-0.1667, 0.0000] | **0.2374 [0.1430, 0.3361]** |
| random_forest | 0.75 | **0.2041 [0.1128, 0.3014]** | -0.0333 [-0.1667, 0.0000] | **0.2374 [0.1430, 0.3361]** |
| random_forest | 1.00 | **0.2041 [0.1128, 0.3014]** | -0.0333 [-0.1667, 0.0000] | **0.2374 [0.1430, 0.3361]** |

Bold = 95% CI excludes zero (`detectably_nonzero`). See
`figures/delta_inf_by_model.png` and `figures/delta_comparison_severity1.png`.

The ρ = 0 self-test passes exactly for all three models (every delta
0.0000, zero-width interval) — the harness is not confounded by model
choice.

## 3. Runtime

| Model | Seconds / seed (fit + score, both arms) | Relative to logistic regression |
|---|---|---|
| logistic_regression | ~0.008–0.009 | 1x |
| linear_svm | ~0.013–0.016 | ~1.7x |
| random_forest | ~0.17–0.18 | ~20x |

Full sweep (5 severities × 20 seeds × 2 arms): logistic regression ~0.9s,
linear SVM ~1.5s, random forest ~17.2s. See `figures/runtime_by_model.png`.

## 4. Does model choice change the conclusion? Yes — and for two different reasons.

**Random forest reaches a conclusion logistic regression cannot.**
Logistic regression's Δ_inf never has a CI excluding zero at any severity
(matching `002-subject-wise-split/`'s original finding exactly — a useful
cross-check that this run reproduces prior results). Random forest's Δ_inf
is `detectably_nonzero` at ρ ≥ 0.5, with Δ_inf = 0.204 [0.113, 0.301]. **On
the identical dataset, splits, and `D_ref`, random forest licenses a claim
("leakage detectably inflates AUROC") that logistic regression's own
results explicitly forbid** (methodology §6.6: a zero-containing interval
is not evidence of no effect, but it is not evidence of an effect either —
it is `undecided`).

*Mechanism, verified directly*: at ρ ≥ 0.5, random forest's leaky-arm score
R_leak and its D_ref score T_leak are **exactly 1.0 on every one of the 20
seeds** — a 200-tree forest with only 4 features perfectly memorizes a
training fold once any nontrivial subject-crossing leakage is present, and
that memorization generalizes flawlessly to `D_ref` too (the model has
learned to key on subject-identity-correlated feature combinations, not
biology). Its *clean*-arm score stays noisy and imperfect (0.43–1.0 across
seeds, never memorized) because no leakage is available to exploit. Δ_inf
is therefore pinned at (1.0 − clean-arm mean) for every severity above the
point where at least one subject-group is disturbed, explaining the
identical 0.2041 point estimate repeated at ρ ∈ {0.5, 0.75, 1.0}. This is a
textbook, mechanistically-explained ceiling effect, not noise.

**Linear SVM's results are not trustworthy as reported, and this itself
needed to be diagnosed rather than published at face value.** At ρ = 0.5,
linear SVM's Δ_inf is -0.484 [-0.871, -0.100] — `detectably_nonzero`, and in
the *wrong direction* (leakage appearing to *degrade* rather than inflate
performance, contradicting every directional prediction in methodology
§10.3). Diagnosis, run directly against this repository's real OASIS
records (not simulated): `CalibratedClassifierCV(LinearSVC, cv=3, sigmoid)`
— the wrapper needed only because `models.pipeline.score_pipeline`'s AUROC
path calls `predict_proba`, which plain `LinearSVC` lacks — collapses to a
near-flat, occasionally rank-inverted probability output when each of its
3 internal calibration folds holds only ~20 training records over 4
features. On one concrete example (seed 0, severity 0.5, leaky arm): the
*same* fitted `LinearSVC`'s raw `decision_function` ranks its test fold at
AUROC = 0.909 (a sound, unremarkable score, in the same range logistic
regression achieves), while the calibrated `predict_proba` derived from it
scores AUROC = 0.195 on the identical predictions — because the calibrated
probabilities span only 0.33–0.49 for the positive class and rank the test
records almost backwards relative to the model's own decision boundary.
**The wide, sign-flipping Δ_inf for linear SVM is very likely an artifact
of sigmoid probability calibration breaking down at this sample size, not
evidence that linear SVMs experience L3 leakage differently from logistic
regression.** No fix was applied to the model wrapper for this report —
`CalibratedClassifierCV` is a standard, defensible scikit-learn mechanism,
and forcing it to look better here would hide a real, generalizable
caveat: **any model family whose AUROC scoring depends on post-hoc
probability calibration is unsafe to compare at this cohort size**, and
that caveat did not exist in this project before this experiment.

**Runtime does not track leakage sensitivity.** Random forest is ~20x
slower than logistic regression and shows the largest, most confident
effect; linear SVM is only ~1.7x slower and shows the least trustworthy
one. Cost and evidentiary value are unrelated here.

## Conclusion

Detection is provably model-invariant (M2 never fits a model). Quantification
is not: on the identical dataset, splits, and `D_ref`, model choice changes
whether Δ_inf is decidable at all (logistic regression: never; random
forest: yes, from ρ ≥ 0.5), and — for one family (linear SVM) — can produce
a spurious, wrong-signed, statistically "significant" result traceable to a
specific, identified implementation artifact (small-sample sigmoid
calibration) rather than to the leakage mechanism under study. Any
single-model quantification claim from this framework, including
`002-subject-wise-split/`'s own logistic-regression-only result, should be
read as conditional on model family, not as a property of the leakage type
itself — exactly the caveat methodology §6.5 already anticipated by
declaring model family a blocking factor, now backed by a concrete,
diagnosed example of why that matters.
