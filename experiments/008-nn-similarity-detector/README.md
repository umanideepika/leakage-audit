# 008 — Identity-free leakage detection (nearest-train-neighbour similarity)

**Question.** Most public imaging benchmarks ship without patient ids. Can patient (L3) leakage be detected without them, and how does that compare with the structural detector, which needs recovered ids?

**Protocol** (`baselines/nn_similarity.py`, `baselines/run_nn_similarity_kaggle.py`, `configs/experiment/008-nn-similarity-detector.yaml`):
- **Data.** The 6,400 Kaggle originals with recovered subjects (200 subjects).
- **Embeddings.** Frozen ImageNet ResNet-18 features of brain-cropped images, L2-normalised (`identity.augmented_matching.embed`).
- **Statistic.** The mean over test images of the max cosine similarity to any training image.
- **Threshold.** The 95th percentile of the statistic over clean (subject-grouped) splits on calibration seeds 0–19. Evaluation uses disjoint seeds 100–119, so the threshold is tuned on held-out data, as the protocol requires.
- **Splits.** L3 injection (`injection.arms.construct_arms`) at severity ∈ {0.02, 0.05, 0.1, 0.25, 0.5, 1.0}, both leaky and clean arms, plus the naive record-level random 80/20 split.
- **Comparator.** The structural detector (`audits.l3_group`) on the same splits.
