# 010 — Architecture check: EfficientNet-B0 under naive vs subject-grouped splits

**Question.** Experiment 007's CNN result (Δ_inf ≈ 0.38, unseen-patient accuracy ≈ majority baseline) rests on one architecture, ResNet-18. Does it hold for a second, structurally different CNN?

**Hypothesis (recorded before the run).** Same pattern as 007:
- leak arm: high accuracy on its own fold, near-majority accuracy on unseen patients, Δ_inf clearly above 0 (subject-level CI excludes 0);
- clean arm: R ≈ T;
- subject-level random labels: leak arm far above chance, clean arm at chance.

A 1-seed, 1-epoch smoke run (not a result) gave leak R 0.810 / T 0.536, clean R 0.570 / T 0.505.

**Protocol.** Identical to 007 (`configs/experiment/010-cnn-efficientnet-b0.yaml`) except `cnn.arch: efficientnet_b0` (torchvision, ImageNet-pretrained, final linear layer replaced):
- same 6,400 originals, same 41 held-out subjects (holdout seed 0), same 5 seeds, same splits;
- same recipe: AdamW, lr 3e-4, weight decay 1e-4, batch 64, 8 epochs, no augmentation, no tuning. The recipe was not re-tuned for EfficientNet; this is deliberate (no tuning on either arm) and a limitation.
- Metrics, deltas, McNemar and random-label control as in 007; subject-level BCa intervals via `--summarize-only`.

**Run.** `bash experiments/010-cnn-efficientnet-b0/run.sh` (≈ 2 h on Apple-silicon MPS, ~40 s/epoch). Log: `logs/010-cnn-efficientnet-b0/run.log`. Table: `outputs/010-cnn-efficientnet-b0/tables/table15-cnn-efficientnet-b0.tex`.
