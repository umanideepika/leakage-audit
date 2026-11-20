# 010 — Results (2026-11-16)

Source: `outputs/010-cnn-efficientnet-b0/metrics/{trials.csv,summary.csv,summary_subject_level.csv,mcnemar_heldout.csv,heldout_subjects.json}`; LaTeX: `tables/table15-cnn-efficientnet-b0.tex`. Log: `logs/010-cnn-efficientnet-b0/run.log`. 20 trainings, ~300 s each on MPS (some much longer: the Mac slept mid-run; wall-clock only, results unaffected).

Held-out set T: the same 41 subjects / 1,312 slices as 007 (majority-class accuracy 0.488).

| Labels | Arm | Acc. R (own fold) | Acc. T (unseen patients) | macro-AUROC R | macro-AUROC T |
|---|---|---|---|---|---|
| true | leak | **0.970** | 0.522 | 0.998 | 0.647 |
| true | clean | 0.553 | 0.517 | 0.707 | 0.659 |
| subject-random | leak | **0.958** | 0.439 | 0.997 | 0.501 |
| subject-random | clean | 0.394 | 0.465 | 0.467 | 0.526 |

**Deltas (accuracy, subject-level 95% BCa):**
- True labels: **Δ_inf = 0.412 [0.346, 0.480]**; Δ_deg = −0.005 [−0.034, 0.015]; Δ_tot = 0.417 [0.354, 0.481].
- Random labels: **Δ_inf = 0.590 [0.538, 0.645]**; Δ_deg = 0.026 [−0.001, 0.054].

**McNemar on T (true labels):** p = 0.31, 0.021, 0.22, 0.71, 0.55; no consistent difference between leak and clean models on unseen patients.

**Reading.** The hypothesis holds. 007's result does not hinge on ResNet-18: EfficientNet-B0 fits the naive split even better (R 0.970 vs 0.895), gains nothing on unseen patients (0.522 vs 0.515), so Δ_inf is slightly larger (0.41 vs 0.38). Δ_deg ≈ 0 again. Under patient-level random labels the naive split still scores 0.958.

**Caveats.** Recipe not tuned for EfficientNet (deliberately identical to 007); 5 seeds; one ModerateDemented subject in T; MPS non-determinism.
