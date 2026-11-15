# 007 — CNN accuracy under naive vs subject-grouped splits on the Kaggle originals

**Question.** The Kaggle Alzheimer's papers report 95–99% CNN accuracy using record-level (slice-level) splits. Experiment 006 showed that such a split puts every test image's patient in training. Does that inflate CNN accuracy, and by how much, compared with a split that keeps patients apart?

**Hypothesis (recorded before the full run).** The leaky arm scores far higher on its own test fold than on unseen patients (large Δ_inf). The clean arm scores about the same on both. Under subject-level random labels, the leaky arm stays well above chance (it recognises patients) and the clean arm drops to chance.

A 1-seed, 1-epoch smoke run (not reported as a result) gave:
- leak: R 0.872 / T 0.481
- clean: R 0.547 / T 0.542

**Protocol** (`configs/experiment/007-cnn-kaggle-leakage.yaml`, `experiment/run_cnn_kaggle.py`):
- **Data.** The 6,400 176×208 originals and their recovered OASIS-1 subjects (decision 0003): 200 subjects × 32 slices.
- **Common held-out set (T).** 20% of subjects per class (41 after per-class rounding: 20/14/6/1), stratified by class, drawn once (seed 0), never trained on. Subject list: `outputs/007-cnn-kaggle-leakage/heldout_subjects.json`.
- **Arms**, on the 159 working subjects, 5 seeds:
  - leak = random 80/20 image split
  - clean = subject-grouped 80/20 split, **stratified by class** (`splits.stratified_grouped_split`). A class with a single working subject (ModerateDemented, 1 subject after the hold-out) stays in train. The first launch used an unstratified grouped split and crashed on seed 1, when the only Moderate subject landed in test; that run was discarded and not reported.
- **Model.** ResNet-18, ImageNet-pretrained (torchvision); AdamW, lr 3e-4, weight decay 1e-4, batch 64, 8 epochs; no augmentation; identical recipe for both arms. No hyperparameter tuning on either arm.
- **Metrics.**
  - Accuracy, macro-F1 and macro OvR AUROC on R (own test fold) and T (held-out subjects).
  - Δ_inf / Δ_deg / Δ_tot on accuracy, with seed-level BCa intervals.
  - Exact McNemar test, leak vs clean model, on the shared T.
- **Control.** Subject-level random labels (a permutation of the subjects' classes, all slices of a subject sharing it), same arms and seeds.

**Known limitations.**
- 5 seeds.
- Seed-level intervals only. The group bootstrap module is binary-AUROC-only; a multi-class / accuracy version is future work.
- GPU (MPS) training is not bit-for-bit deterministic.
- The held-out set has a single ModerateDemented subject.

**Run.** `bash experiments/007-cnn-kaggle-leakage/run.sh` (≈ 60–80 min on Apple-silicon MPS). Log: `logs/007-cnn-kaggle-leakage/run.log`.
