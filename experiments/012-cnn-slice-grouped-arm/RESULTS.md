# 012 — Results (2026-11-21)

Source: `outputs/012-cnn-slice-grouped-arm/metrics/{trials.csv,decomposition.csv,arm_accuracy.csv}`; LaTeX: `tables/table17-leak-decomposition.tex`. Log: `logs/012-cnn-slice-grouped-arm/run.log`. 5 trainings, ~825 s each on MPS. The leak and clean arms are 011's (same seeds, working images, T, recipe).

| Seed | slice R | slice T |
|---|---|---|
| 0 | 0.938 | 0.527 |
| 1 | 0.930 | 0.530 |
| 2 | 0.956 | 0.473 |
| 3 | 0.952 | 0.558 |
| 4 | 0.953 | 0.543 |
| **mean** | **0.946** | 0.526 |

| Arm | Acc. R | Acc. T |
|---|---|---|
| leak (image split, 011) | 0.964 | 0.540 |
| slice (slice-grouped) | 0.946 | 0.526 |
| clean (subject split, 011) | 0.472 | 0.518 |

**Decomposition of Δ_inf (accuracy, subject-level 95% BCa, 2000 resamples):**
- total (leak vs clean): 0.470 [0.393, 0.542]
- **copies (leak vs slice): 0.004 [−0.021, 0.033]**
- **patient (slice vs clean): 0.465 [0.398, 0.537]**

**Hypothesis check.**
- Part 1 holds. The patient component is clearly above 0: the slice arm stays at R 0.946 vs T 0.526.
- Part 2 is **refuted**. The copy component is ≈ 0, and its interval includes 0.

**Reading.**
- Almost all of the full-corpus inflation is patient leakage. Other slices of the same patient are enough for the network to recognise the patient. Exact copies of the test slice add nothing measurable on top.
- So de-duplicating an augmented corpus (removing the 87.5% same-slice overlap) leaves the reported accuracy essentially unchanged, and only a subject-level split fixes it.
- This revises the earlier paper sentence ("stronger leakage than patient overlap alone"). In accuracy terms the copies are redundant with patient overlap. They are not stronger.

**Caveats.**
- 5 seeds.
- Images with an undetermined slice (propagated copies with neighbours on several slices) are grouped by near-duplicate cluster.
- Same untuned recipe as 011.
