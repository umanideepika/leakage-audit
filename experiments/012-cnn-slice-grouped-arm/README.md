# 012 — Slice-grouped arm: copies vs patient in the full-corpus inflation

**Question.** On the full 44k corpus, 87.5% of resolved test images of a naive split have a copy of the *same slice* in training (006 part 2). How much of 011's accuracy inflation comes from those copies, and how much from other slices of the same patient?

**Design.** A third arm on 011's working images, seeds, held-out subjects T and recipe: a class-stratified split grouped by OASIS slice (`subject@z`; images whose slice is unknown are grouped by their near-duplicate cluster; 6 such clusters span more than one subject, which only keeps more images together). All copies of a slice stay together; a patient's other slices may still cross. Because Δ_inf is linear,
Δ_inf(leak, clean) = Δ_inf(leak, slice) [copies] + Δ_inf(slice, clean) [patient],
each with a subject-level BCa interval (`experiment/leak_decomposition.py`).

**Hypothesis (recorded 2026-11-20, before the run).** Removing copies alone does not remove the inflation: the slice arm's own-fold accuracy stays well above its unseen-patient accuracy, so the patient component is clearly > 0. The copy component is also > 0 (011's leak arm sees exact copies of test slices).

**Run.** `bash experiments/012-cnn-slice-grouped-arm/run.sh` (≈ 1.5 h on MPS; needs 011's predictions). Table: `outputs/012-cnn-slice-grouped-arm/tables/table17-leak-decomposition.tex`.
