# 009: Results

## Step 1: duplicate contamination (L2) of the shipped split

Source: `outputs/009-brain-tumor-case-study/duplicates/metrics/{summary.json,cross_split_duplicate_groups.csv,label_conflict_groups.csv} (per-image table: duplicates/images.csv, untracked)`. Runtime about 15 s.

| | Exact (sha256) | Near (fuzzy pHash, closed over exact) |
|---|---|---|
| duplicate groups | 153 (340 images) | 546 (1,828 images) |
| groups crossing Training/Testing | **0** | **304** |
| test images with a duplicate in train | 0 / 1,600 | **453 / 1,600 (28.3%)** |
| … by class | n/a | notumor 339/400 (85%), meningioma 104/400, glioma 8, pituitary 2 |
| groups with conflicting labels | 0 | 2 (10 images) |

**Reading.**
- The shipped split was evidently exact-deduplicated: no byte-identical copy crosses it. But 28% of test images are near-copies of training images, the same slice re-encoded or rescaled.
- Near-duplicates are concentrated in the no-tumor class, where groups of up to 20 copies of a few slices straddle the split.

**Validation.** A visual check of 12 random cross-split groups (4 each from notumor, meningioma and glioma) showed the same slice in every train/test pair. One pair shows the *same picture* labelled glioma in one copy and meningioma in another: label noise as well as leakage. The near-duplicate thresholds were calibrated on Alzheimer's MRI, so these counts are measurements under those thresholds. A larger labelled spot-check has not been done.

## Step 2: identity-free NN-similarity check of the shipped split

Source: `outputs/009-brain-tumor-case-study/nn_similarity/metrics/nn_similarity_shipped_split.json` (`baselines/run_nn_similarity_folder.py`, 1 test).
- **Calibration.** 20 re-splits that keep every near-duplicate group whole, at the shipped test fraction (0.222). The threshold (95th percentile) is 0.9337.
- **Shipped split statistic 0.9462**: verdict **leaky**, above 100% of the calibration splits.
- **Naive random re-splits:** flagged 20/20.
- **Caveat.** Near-duplicate groups stand in for patients here, so the "clean" calibration is only clean with respect to what hashing can see. Same-patient different-slice leakage would remain inside the calibration splits, which makes this test conservative.
