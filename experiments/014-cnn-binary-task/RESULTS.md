# 014 — Results (2026-11-21)

Source: `outputs/014-cnn-binary-task/metrics/{trials.csv,summary.csv,summary_subject_level.csv,mcnemar_heldout.csv}`; LaTeX: `tables/table19-cnn-binary-task.tex`. Log: `logs/014-cnn-binary-task/run.log`. 10 trainings, 3–11 min each on MPS.

Task: NonDemented vs Demented (any CDR > 0). Same 41 held-out subjects, same splits and recipe as 013. T has 640 NonDemented / 672 Demented slices, so the majority rate is 0.512.

| Seed | leak R | leak T | leak best ep. | clean R | clean T | clean best ep. |
|---|---|---|---|---|---|---|
| 0 | 0.988 | 0.636 | 17 | 0.692 | 0.647 | 2 |
| 1 | 0.989 | 0.622 | 15 | 0.720 | 0.688 | 3 |
| 2 | 0.991 | 0.634 | 22 | 0.633 | 0.700 | 3 |
| 3 | 0.976 | 0.612 | 22 | 0.748 | 0.621 | 15 |
| 4 | 0.996 | 0.636 | 28 | 0.589 | 0.675 | 9 |
| **mean** | **0.988** | 0.628 | | 0.676 | **0.666** | |

Best epochs are 1-based. AUROC: leak R 0.999 / T 0.696; clean R 0.739 / T 0.731.

**Deltas (accuracy, subject-level 95% BCa, 2000 resamples):**
- **Δ_inf = 0.350 [0.249, 0.452]**
- Δ_deg = 0.038 [−0.048, 0.123]
- Δ_tot = 0.312 [0.260, 0.370]

**McNemar on T:** p = 0.44, 2e-5, 2e-4, 0.40, 0.013. On all three significant seeds the clean model is the more accurate one.

**Hypothesis check (pre-registered):**
1. Clean T ≥ 0.60: **holds** (0.666, AUROC 0.731).
2. Δ_inf > 0.2: **holds** (0.350 [0.249, 0.452]).
3. Δ_deg ≈ 0: **holds at the subject level**, since the interval includes 0. McNemar hints that the naive model is slightly worse on new patients.

**Reading.**
- The "the models learn nothing anyway" objection is answered. On the binary task the honest pipeline is clearly above chance on unseen patients, and its own-fold estimate (0.676) matches its unseen-patient accuracy (0.666).
- The naive pipeline reports 0.988 but delivers 0.628. That is an overstatement of 0.35, or 36 percentage points.

**Caveats.**
- 5 seeds.
- One recipe.
- Slice-level evaluation, with no patient-level aggregation.
- MPS non-determinism.
