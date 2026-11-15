# 0003 — The Kaggle corpus is linkable to OASIS-1 subjects; it is not `undecidable` for L3

**Date:** 2026-11-15
**Status:** accepted. Confirmed on the full OASIS-1 release (discs 1–12) on 2026-11-15; see "Confirmation" below.
**Supersedes:** the L3 `undecidable` verdict for Kaggle (methodology §5/§8) and the paper claim that "no patient identifier is recoverable from Kaggle under any method applied"

## What changed

The paper and methodology said Kaggle carries no recoverable patient identifier. The only method actually tried was exact equality of a 256-bit dHash between Kaggle images (`src/leakaudit/data/duplicates.py`), which can only find copies *within* Kaggle. It cannot find where Kaggle images came from.

A cross-corpus method (`src/leakaudit/identity/oasis_crosslink.py`) now links Kaggle images to OASIS-1 subjects. It matches each Kaggle 176×208 image against every transposed axial slice of every OASIS-1 `PROCESSED/MPRAGE/T88_111/*_t88_masked_gfc.img` volume (176×208×176) by 256-bit pHash Hamming distance. A link requires distance ≤ 12 and a margin of ≥ 10 bits over the nearest slice of any *other* subject.

## Evidence (disc 1 only: 39 subjects)

Run: `python -m leakaudit.identity.build_oasis_crosslink`, output `data/processed/kaggle_alzheimer_4class/oasis_crosslink{.csv,_summary.json}`.

- **6,446** Kaggle 176×208 images queried and **704** linked, to **22** distinct subjects.
- **Distances split into two groups:** 704 images at pHash distance 0–8, then **none** between 9 and 29, and everything else ≥ 30.
- **Independent check 1, labels.** These were never used for matching. For **704/704** linked images, the Kaggle class equals the class implied by the linked subject's OASIS CDR (0 → NonDemented, 0.5 → VeryMild, 1 → Mild).
- **Independent check 2, pixels.** Pearson correlation over in-brain voxels at the matched slice is **≥ 0.995** for every link (median 0.997).
- **Structure.** Every linked subject contributes **exactly 32 consecutive axial slices, z = 71–102**, and no OASIS slice is linked twice.
- **Selection.** All 12 disc-1 subjects with CDR > 0 are linked, 10 of 13 with CDR = 0, and 0 of 14 without a CDR.

## Inference to be confirmed with the full release

The original Kaggle release has 3,200 / 2,240 / 896 / 64 images (Non / VeryMild / Mild / Moderate). Dividing by 32 slices per subject gives 100 / 70 / 28 / 2 subjects. The full OASIS-1 cross-sectional table has **70 subjects at CDR 0.5, 28 at CDR 1, and 2 at CDR 2**, which is exactly the demented counts, and 135 at CDR 0. The prediction is that the 6,400-image Kaggle original set is **every demented OASIS-1 subject plus 100 of the 135 CDR-0 subjects: 200 people × 32 slices**. The full-release run should link about 6,400 of 6,446 images (the other 46 are 176×208 augmented copies) to exactly 200 subjects.

## Confirmation on the full release (416 subjects, 436 sessions, 62,348 indexed slices)

The prediction held exactly:
- **6,406 / 6,446** queried images linked, to **exactly 200 subjects**: 100 at CDR 0, 70 at CDR 0.5, 28 at CDR 1, 2 at CDR 2. All 6,400 originals linked (5,121 `named` + 1,279 `indexed_export`), plus 6 of the 46 176×208 augmented copies.
- **Label agreement 6,406 / 6,406.** Median in-mask pixel correlation 0.997; the minimum, 0.965, is an augmented copy.
- Every link comes from the MR1 session, z = 71–102. 196 subjects have exactly 32 links, and 4 have 33–34 because of the 6 linked augmented copies.
- The 40 unlinked images are all augmented copies; their nearest distance is ≥ 14.

**Shipped split.** Assuming `named` (5,121) is the original release's train folder and `indexed_export` (1,279) its test folder (the counts match the original release; the folder mapping itself has not been verified against that release), all 200 subjects appear on both sides: about 25–26 slices in train and 6–7 in test each. **1,279 / 1,279 test images have their subject in train.**

**Propagation to augmented copies** (`subject_propagation.py`, one-hop rule, cluster cap 20): 4,845 copies inherit a subject. Label agreement is 4,317/4,317 for subjects held out from tuning (discs 2–12) and 527/528 for disc-1 subjects (the tuning set). Fuzzy-cluster purity: 1,482 of the 1,515 clusters that hold ≥ 2 linked originals contain one subject (97.8%). In total 11,251 / 44,000 images have a subject; 32,749 remain unresolved, almost all of them augmented copies. Coverage is very uneven by class: ModerateDemented has only 68 / 10,000 resolved (its 2 subjects were augmented about 150-fold).

**Lesson.** On disc 1 alone, whole-cluster propagation was only 81.5% label-consistent, because chains attached copies to the wrong indexed subject while the true subject was missing from the index. With the complete reference corpus, the same chains show up as conflicts instead. Propagation is only safe against a complete reference corpus.

## Consequences

- The Kaggle registry can carry a real `subject` group key for the originals. Augmented copies inherit it through their fuzzy content clusters (`fuzzy_clusters.py`), but that propagation step still has to be built and validated.
- Kaggle becomes quantifiable for L3, with a D_ref, instead of L2-only. The headline "unauditable benchmark" result is replaced by a measured one: with 32 slices per subject and roughly 200 subjects, essentially every subject ends up on both sides of a random slice-level split.
- The paper's abstract, introduction, results (§5.1), discussion and conclusion all have to be rewritten around this. The draft's statement "imaging benchmarks distributed without a patient-level identifier cannot be verified as leakage-free by any external audit" is false as a general claim and must be removed.
- Ethics: the recovered identifiers are OASIS-1's own public pseudonyms (`OAS1_xxxx`), already distributed with the source release. No real-world identity is involved.
