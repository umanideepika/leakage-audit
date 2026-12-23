# 014: Binary task (NonDemented vs Demented) under the strong recipe

**Question.** In 007/010/013 the subject-level split reaches only ~0.51 accuracy on unseen patients for the 4-class task, close to the majority rate (0.488). That can be read as "the setup cannot learn anything" rather than "leakage inflates". On the easier, clinically standard binary task (CDR 0 vs CDR > 0), what does a subject-level split achieve, and is the naive split still inflated?

**Design.** Identical to 013: originals, the same 41 held-out subjects, the same splits (stratified on the 4 classes), seeds 0–4, the same strong recipe and arm-level validation. The only change is that the labels are mapped by `label_map` to NonDemented vs Demented (VeryMild + Mild + Moderate). T has 640 NonDemented vs 672 Demented slices, so the majority rate is 0.512. No random-label control.

**Hypothesis (recorded before the run).**
1. The subject-level split's accuracy on T is clearly above the majority rate (≥ 0.60), so the subject-level pipeline does learn signal.
2. The naive split's own-fold accuracy stays far above its T accuracy, so Δ_inf stays large (> 0.2).
3. Δ_deg ≈ 0.

If (1) fails, the 2D slice-level setup cannot detect dementia in unseen patients even on the binary task, and that becomes the finding. If (2) fails, the inflation claim is restricted to the 4-class task.

**Run.** `bash experiments/014-cnn-binary-task/run.sh` (≈ 1 h on MPS). Table: `outputs/014-cnn-binary-task/tables/table19-cnn-binary-task.tex`.
