# 013 — Results (2026-11-21)

Source: `outputs/013-cnn-strong-recipe/metrics/{trials.csv,summary.csv,summary_subject_level.csv,mcnemar_heldout.csv}`; LaTeX: `tables/table18-cnn-strong-recipe.tex`. Log: `logs/013-cnn-strong-recipe/run.log`.

The first launch crashed on batch 1: MPS has no `grid_sample` "border" padding (`run_failed_border_padding.log`). The augmentation now pads with each image's minimum, i.e. its black background. The relaunch ran 10 trainings in 3–9 min each, shortened by early stopping.

Held-out T: the same 41 subjects / 1,312 originals as 007 (majority-class accuracy 0.488).

| Seed | leak R | leak T | leak best epoch | clean R | clean T | clean best epoch |
|---|---|---|---|---|---|---|
| 0 | 0.965 | 0.514 | 15 | 0.494 | 0.486 | 1 |
| 1 | 0.981 | 0.525 | 15 | 0.538 | 0.495 | 8 |
| 2 | 0.983 | 0.509 | 17 | 0.535 | 0.508 | 8 |
| 3 | 0.977 | 0.507 | 13 | 0.646 | 0.555 | 6 |
| 4 | 0.977 | 0.502 | 20 | 0.489 | 0.479 | 2 |
| **mean** | **0.977** | 0.511 | | 0.540 | 0.505 | |

Best epochs are 1-based out of 30, and selected on the arm's own validation set (images for leak, subjects for clean).

macro-AUROC: leak R 0.999 / T 0.655; clean R 0.706 / T 0.696.

**Deltas (accuracy, subject-level 95% BCa, 2000 resamples):**
- **Δ_inf = 0.430 [0.343, 0.507]**
- Δ_deg = −0.007 [−0.035, 0.026]

**Comparison with 007 (plain recipe):**

| | 007 | 013 |
|---|---|---|
| leak R | 0.895 | 0.977 |
| leak T | 0.515 | 0.511 |
| clean R | 0.521 | 0.540 |
| clean T | 0.521 | 0.505 |
| Δ_inf | 0.380 | 0.430 |

**McNemar on T:** p = 0.019, 0.004, 1.0, 9e-5, 0.071. The direction is mixed (seed 3 favours clean), so there is no consistent difference on unseen patients.

**Hypothesis check.**
- Δ_inf stays large (> 0.2): **holds**.
- Unseen-patient accuracy "improves somewhat": **does not hold**. T stays at about 0.51 for both arms.
- The falsifier (clean T rising towards leak R) did not happen.

**Reading.**
- The weak-model critique is answered. A careful recipe raises only the inflated own-fold number (0.895 → 0.977), and Δ_inf grows rather than shrinks.
- Accuracy on new patients does not move.
- The validation sets mirror the test folds. Image-level validation keeps improving and picks late epochs (13–20). Subject-level validation peaks early (1–8). A naive pipeline's own model selection therefore also rewards patient recognition.
- AUROC on T rises somewhat for the clean arm (0.696 vs 0.655 for leak), but accuracy does not. The 4-class task is genuinely hard at the slice level.

**Caveats.**
- 5 seeds, and no random-label control.
- One recipe, not a hyperparameter search.
- One ModerateDemented subject is in T.
- MPS non-determinism.
