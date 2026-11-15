# 007 — Results (2026-11-15)

Source: `outputs/007-cnn-kaggle-leakage/metrics/{trials.csv,summary.csv,summary_subject_level.csv,mcnemar_heldout.csv,heldout_subjects.json}`; LaTeX: `tables/table9-cnn-kaggle-leakage.tex`. Per-image predictions are in `predictions/` (untracked, regenerable). Log: `logs/007-cnn-kaggle-leakage/run.log`. 20 trainings, ~170 s each on MPS.

**Held-out subjects (T):** 41 subjects / 1,312 slices; class mix Non 48.8%, VeryMild 34.1%, Mild 14.6%, Moderate 2.4%. Majority-class accuracy 0.488.

| Labels | Arm | Acc. R (own fold) | Acc. T (unseen patients) | macro-AUROC R | macro-AUROC T |
|---|---|---|---|---|---|
| true | leak (naive slice split) | **0.895** (0.641–0.979) | 0.515 | **0.997** | 0.644 |
| true | clean (subject split) | 0.521 | 0.521 | 0.668 | 0.622 |
| subject-random | leak | **0.934** (0.875–0.992) | 0.451 | 0.996 | 0.491 |
| subject-random | clean | 0.404 | 0.476 | 0.468 | 0.499 |

**Deltas (accuracy; subject-level 95% BCa; seed-level in brackets):**
- True labels: **Δ_inf = 0.380 [0.285, 0.482]** (seed-level [0.217, 0.441]); Δ_deg = 0.007 [−0.051, 0.070]; Δ_tot = 0.373 [0.297, 0.450].
- Random labels: **Δ_inf = 0.555 [0.491, 0.624]**; Δ_deg = 0.025 [−0.015, 0.068].

**McNemar on the shared T (leak vs clean model, true labels):** p = 0.0001, 0.0002, 0.51, 0.71, 0.024 across seeds, with the direction differing between seeds (leak better in seed 0, clean better in seeds 1 and 4). There is no consistent difference between the models on unseen patients.

**Reading.**
1. A naive slice-level split reproduces the 90–98% accuracies reported for this benchmark. The same models score ~52% on patients they have not seen, barely above the 48.8% majority baseline (macro-AUROC ~0.63).
2. The inflation is large and resolved under subject-level resampling (Δ_inf ≈ 0.38). It is inflation of the *estimate*, not degradation of the *model* (Δ_deg ≈ 0): training on the leaky split does not make the model worse on new patients, it makes the reported number wrong.
3. **Randomization test.** With labels randomly reassigned per patient, so there is no diagnostic signal, the naive split still scores 87–99% (mean 0.934), while the subject split is at or below chance. The naive-split accuracy is patient recognition, demonstrated directly.

**Caveats.**
- 5 seeds; seed 4's leak arm under-trained (R 0.641), which widens the seed-level interval.
- One recipe (ResNet-18, 8 epochs, no augmentation, no tuning).
- A single ModerateDemented subject in T.
- MPS training is not bit-for-bit deterministic.
- The first launch crashed and was discarded (see README).
