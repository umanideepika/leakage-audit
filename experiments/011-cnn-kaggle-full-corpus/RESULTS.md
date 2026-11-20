# 011 — Results (2026-11-20)

Source: `outputs/011-cnn-kaggle-full-corpus/metrics/{trials.csv,summary.csv,summary_subject_level.csv,mcnemar_heldout.csv,heldout_subjects.json}`; LaTeX: `tables/table16-cnn-kaggle-full-corpus.tex`. Log: `logs/011-cnn-kaggle-full-corpus/run.log` (restarted 2026-11-20 with per-trial resume; the stalled 2026-11-16 attempt is kept as `run_stalled_2026-11-16.log` / `predictions_stalled_2026-11-16`). 10 trainings (true labels only), ~14–16 min each on MPS.

Working corpus: 25,735 images from 159 subjects. Held-out T: the same 41 subjects / 1,312 originals as 007 and 010 (majority-class accuracy 0.488).

| Seed | leak R | leak T | clean R | clean T |
|---|---|---|---|---|
| 0 | 0.948 | 0.562 | 0.489 | 0.530 |
| 1 | 0.951 | 0.547 | 0.468 | 0.522 |
| 2 | 0.983 | 0.537 | 0.463 | 0.525 |
| 3 | 0.972 | 0.535 | 0.509 | 0.500 |
| 4 | 0.964 | 0.518 | 0.430 | 0.513 |
| **mean** | **0.964** | 0.540 | 0.472 | 0.518 |

macro-AUROC: leak R 0.999 / T 0.671; clean R 0.652 / T 0.649.

**Deltas (accuracy, subject-level 95% BCa, 2000 resamples):**
- **Δ_inf = 0.470 [0.393, 0.542]** (seed-level BCa [0.438, 0.511]).
- Δ_deg = −0.022 [−0.057, 0.009]: the naive-split model is not worse on unseen patients.
- Δ_tot = 0.492 [0.425, 0.562].

**McNemar on T:** p = 0.006, 0.074, 0.36, 0.003, 0.74. Where significant, the *leak* model is slightly better on T (a_only > b_only), consistent with Δ_deg ≤ 0.

**Reading.** The hypothesis holds on all three points:
- Own-fold accuracy (0.964) exceeds 007's leak arm (0.895).
- Unseen-patient accuracy stays near the majority baseline (0.540 vs 0.488).
- Δ_inf (0.47) is larger than 007's (0.38) and 010's (0.41).

The clean arm keeps R and T close (0.472 vs 0.518). Adding the augmented copies raises only the reported number, not generalization.

**Caveats.**
- 5 seeds, and no random-label control.
- 21% of the release is excluded (unresolved images).
- One ModerateDemented subject is in T.
- MPS non-determinism.
- The clean arm's T accuracy is only 0.03 above majority. The recipe (identical to 007) is not tuned, and that is what experiment 013 tests.
