# 0006 — Resolve augmented Kaggle copies by embedding retrieval + NCC verification

**Date:** 2026-11-15
**Status:** accepted

## Problem

After cross-linking (0003) and one-hop hash propagation, 32,749 of the 44,000 Kaggle images, all augmented copies, still had no subject. Coverage was worst for ModerateDemented: 68 / 10,000, because its 2 subjects were augmented about 150-fold. The augmentations are small rotations, flips, crops/zooms and intensity changes, and pHash is not invariant to rotation.

## Method (`identity/augmented_matching.py`)

1. **Canonicalise:** crop to the brain bounding box and resize to 128×128.
2. **Retrieve:** the top 10 originals by frozen ImageNet ResNet-18 embedding cosine similarity.
3. **Verify:** the best NCC over {flip, no flip} × rotations −20°…+20° (2.5° steps).
4. **Accept** iff NCC ≥ 0.93 **and** the margin over the best other subject is ≥ 0.03.

Matching never uses labels.

## Calibration and its honest accounting

- **Known answers:** 300 copies already resolved by hashing. Retrieval recall@10 is 97.7%. The true subject's best NCC has median 0.994 (5th percentile 0.963); the best other subject never exceeds 0.901.
- **Threshold choice:** the thresholds were chosen by looking at label agreement on a **tuning sample of 400 unresolved copies**: `tuning_sample()`, seed 0, in `subject_assignments.csv` row order (verified identical to the exploratory probe's sample). There, 281/400 were accepted at 100% agreement.
- **Reporting:** precision is reported **excluding** that sample.

## Result (full run, CPU, about 10 min)

- 23,554 / 32,749 linked (71.9%), to all 200 subjects.
- **Label agreement 23,273 / 23,273 (100%) excluding the tuning sample.** For unlinked images, the best guess agrees with the label only 37%, near chance for 4 classes, so the rejected set really is ambiguous.
- **By class:** ModerateDemented 6,662 / 9,932, NonDemented 6,294 / 8,102, VeryMild 5,504 / 7,414, Mild 5,094 / 7,301.
- **Overall coverage** after folding the links into `subject_assignments.csv` (source `augmented_match`): **34,805 / 44,000 (79.1%)**.

## Consequences

- Experiment 006: the lower bound on test images whose patient is in train under a random split of the full 44k corpus rises from 25.6% to 79.1%. Among resolved images it is 100%.
- 9,195 images (20.9%) remain unresolved. Every L3 count on the full corpus is still a lower bound.
