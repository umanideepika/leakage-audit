# 006 — Kaggle subject (L3) leakage with recovered patient ids

**Question.** Kaggle Alzheimer's distributes no patient id. Once subjects are recovered by cross-linking to OASIS-1 (decisions 0003, 0004), how much patient leakage do the splits used in practice contain?

**Protocol.**
- **Registry.** `identity.registry.build_kaggle_subject_identity`. Recovered subjects, both direct and propagated, form groups; unresolved images are singletons, so every count is a lower bound.
- **Scopes:** all 44,000 images, and the 6,400 176×208 originals.
- **Splits:** 20 seeds × {random 80/20 record split (naive arm), grouped split (clean control)}.
- **Measures:** structural L3 verdict (`audits.l3_group`), subjects present in both folds, and the fraction of test images whose subject has a train image (over all test images and over resolved test images).
- **Shipped splits** are audited separately by the cross-link folder mode (see the RESULTS pointers).

**Self-test.** The grouped arm must be `clean` with 0 leaked test images on every seed.

**Run.** `bash experiments/006-kaggle-subject-leakage/run.sh`. Outputs go to `outputs/006-kaggle-subject-leakage/`.
