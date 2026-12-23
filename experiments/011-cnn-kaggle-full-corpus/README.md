# 011: CNN on the full 44k augmented corpus

**Question.** Many published studies train on the full 44,000-image Kaggle release, in which ~38k images are augmented copies of the 6,400 originals. A naive split then also puts augmented copies of a test image into training (L2 on top of L3). How large is the inflation in that setting?

**Hypothesis (recorded before the run).** Own-fold accuracy is at least as high as 007's leak arm (copies of the test image itself are in training), unseen-patient accuracy stays near the majority baseline, so Δ_inf ≥ 007's. The clean arm stays R ≈ T.

A 1-seed, 1-epoch smoke run (not a result) gave leak R 0.926 / T 0.518, clean R 0.450 / T 0.488.

**Protocol** (`configs/experiment/011-cnn-kaggle-full-corpus.yaml`, `corpus: full` in `experiment/run_cnn_kaggle.py`):
- **Corpus.** All 44,000 images, minus:
  - 9,195 with no recovered subject (they cannot be placed in a grouped split, and could be copies of held-out subjects);
  - 1 copy whose label disagrees with its subject's originals (OAS1_0035, propagated from the disc-1 subjects used to tune propagation): treated as unresolved;
  - 7,757 augmented copies of held-out subjects (never trained on).
  - Result: 25,735 working images from 159 subjects.
- **Resizing.** Augmented copies (180×180, 200×190) are resized bilinearly to the originals' 176×208; originals are untouched.
- **T.** The same 41 held-out subjects' 1,312 originals as 007 and 010, so T is identical across the three experiments.
- **Arms.** leak = random 80/20 image split over the working images; clean = class-stratified subject-grouped 80/20 split. 5 seeds.
- **Model.** ResNet-18, recipe identical to 007 (8 epochs, so ~5× the gradient steps of 007).
- **No random-label control** (compute budget: ~17 min per training).

**Known limitations.** Excluding unresolved images makes the corpus 79% of what published studies train on; the excluded images are disproportionately ones the identity pipeline could not match. Resizing may differ from what each published study did.

**Run.** `bash experiments/011-cnn-kaggle-full-corpus/run.sh` (≈ 3 h on MPS). Log: `logs/011-cnn-kaggle-full-corpus/run.log`. Table: `outputs/011-cnn-kaggle-full-corpus/tables/table16-cnn-kaggle-full-corpus.tex`.
