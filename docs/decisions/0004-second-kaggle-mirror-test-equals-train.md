# 0004 — A second Kaggle Alzheimer's mirror ships test = train, and links to the same 200 subjects

**Date:** 2026-11-15
**Status:** accepted

## What was found

A second public upload of "Alzheimer's Dataset (4 class of Images)" (`data/raw/kaggle_alzheimer_mirror_trainTest/`, see `data/MANIFEST.md`) was downloaded to verify the shipped train/test folder mapping of the main corpus. It cannot do that, because it ships a different split. Instead it is a second real, independently occurring leakage case:

- **Duplicate leakage (L2), exact:** all 6,400 `test` files are byte-identical to the same-named `train` file. Content hashing finds this without any model.
- **Patient leakage (L3):** cross-linking links all 12,800 images (128×128, resized from 176×208) to **the same 200 OASIS-1 subjects** found in the main corpus, 32 slices each (z = 71–102). Labels agree with CDR for 12,800/12,800, and the median in-mask pixel correlation is 0.996. Every subject is in both splits.

Run: `python -m leakaudit.identity.build_oasis_crosslink --images-dir "data/raw/kaggle_alzheimer_mirror_trainTest/Alzheimer_s Dataset" --out-dir data/processed/kaggle_alzheimer_mirror_trainTest`.

## Why it matters for the paper

1. **Generalisation of identity recovery.** The method works unchanged on a different upload with different resizing (128×128, non-uniform scaling), not only on the copy it was developed on.
2. **A second organic validation case** for the structural detector, besides the Yagis reproduction. Unlike Yagis, it is a *shipped benchmark split*, not a published pipeline's split.
3. **Mirror heterogeneity is itself a finding.** The "same" benchmark circulates as at least two uploads with different splits (5,121/1,279 vs 6,400/6,400 duplicated) and different resolutions. A reported accuracy on "the Kaggle Alzheimer's dataset" is not interpretable without naming the mirror.

## Update (2026-11-15)

The author downloaded what they identified as tourist55 (`~/Downloads/Alzheimer_s Dataset`). It is byte-identical to this mirror (12,800/12,800 files). Whether tourist55's *current* Kaggle version really ships test = train at 128×128, or the download came from a re-upload with the same title, is unconfirmed: commonly cited descriptions of tourist55 (176×208, 5,121/1,279) match the main corpus's originals instead. Do not attribute the test = train finding to tourist55 by name until the dataset page URL and version are confirmed.

## Still open

The main corpus's `named` = train / `indexed_export` = test mapping remains unverified. Verifying it needs the 5,121/1,279 release itself (`tourist55/alzheimers-dataset-4-class-of-images` or an exact re-upload).
