# 009 — Case study: Kaggle Brain Tumor MRI (glioma / meningioma / pituitary / no tumor)

**Question.** Does the protocol transfer to a second widely used, ID-less imaging benchmark?

**Data.** `data/raw/kaggle_brain_tumor/` (see `data/MANIFEST.md`): Training 5,600 / Testing 1,600, 4 balanced classes, 447 distinct image sizes, so a merge of several source corpora.

**Step 1 (done): duplicate contamination (L2) of the shipped split.** `audits/folder_duplicate_audit.py`: sha256 exact copies, plus fuzzy pHash clusters (thresholds as calibrated on Alzheimer's MRI) closed over exact copies.

**Planned:**
- **Step 2.** Identity-free NN-similarity detector on the shipped split (experiment 008's method).
- **Step 3.** Patient recovery by cross-linking to the Figshare brain-tumor dataset (Cheng et al.), which ships patient ids. That needs the Figshare release.
