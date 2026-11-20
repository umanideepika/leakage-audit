# 013 — Stronger training recipe on the originals

**Question.** In 007 both arms reach only ~0.52 on unseen patients (majority rate 0.488) with a deliberately plain recipe (8 epochs, no augmentation, no tuning). Is the large Δ_inf an artifact of a weak model that cannot generalise anyway?

**Design.** 007's protocol (originals, same 41 held-out subjects, same arms and seeds, true labels only) with ResNet-18 trained the way a careful practitioner would: augmentation (random affine ±10°, ±5% shift, 0.9–1.1 scale; brightness/contrast ±10%), label smoothing 0.1, 30 epochs with a cosine schedule, early stopping (patience 8) on a validation set drawn inside each arm's training fold *at that arm's own unit* (images for the naive arm, as naive pipelines do; subjects for the clean arm).

**Hypothesis (recorded 2026-11-20, before the run).** Unseen-patient accuracy improves somewhat but stays far below the naive arm's own-fold accuracy; Δ_inf remains large (> 0.2). If instead the clean arm's T accuracy rises to near the leak arm's R, the paper's claim must be weakened to "the plain recipe is inflated".

**Run.** `bash experiments/013-cnn-strong-recipe/run.sh` (≈ 2 h on MPS). Table: `outputs/013-cnn-strong-recipe/tables/table18-cnn-strong-recipe.tex`.
