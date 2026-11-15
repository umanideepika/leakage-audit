# Dataset Manifest

Every dataset used anywhere in this project must have an entry below **before**
it is used in an experiment. Undocumented data cannot appear in a reported result.

---

## Template — copy for each dataset

## \<dataset name\>

- **Source URL:**
- **Retrieved on:**
- **License / terms of use:**
- **Size / n rows / n subjects:**
- **Checksum (sha256):**
- **Grouping key:** *(the column that must not cross a fold boundary — subject ID, site, patient, session)*
- **Temporal key:** *(if the data has a time order that splits must respect)*
- **Known issues:**
- **Fetch command:**

---

## oasis1

- **Source URL:** https://sites.wustl.edu/oasisbrains/ (OASIS-1 Cross-Sectional, hosted via NITRC-IR/XNAT). Verified against the official OASIS site and NITRC project page.
- **Retrieved on:** Disc 1: not recorded at download time (the earliest raw-file modification timestamp, 2006-07-13, is the archival date embedded in the files, not a download date). **Discs 2–12: downloaded 2026-11-15** as `oasis_cross-sectional_disc{2..12}.tar.gz` and extracted into `data/raw/oasis1/` the same day. Archive sha256s:
  - disc2 `6b65979d07b76e906eb2d81ee84d834844061461396f1c9fc7d284a9c03bed5b`
  - disc3 `7a9eba83b4a155262a938a47330d99c907e070ee845d0ad664cb9d66db62375f`
  - disc4 `466b1a873a2f4a3d98f3901c7d06a459d65f674b2a996de9919baebeaa965ba7`
  - disc5 `78d77f200bd55dda1756b6b2313c787ab0c4e9a065768f5bd15811a6d9d5b9b3`
  - disc6 `ff4403850c3119e94559e2b4c803b9c69a7dcf31fccef2168c0d35f480adc08e`
  - disc7 `cc2635f0864d57c417a115f7ec4d8c00b94f2b00a10bba43b49e2f9f67086cee`
  - disc8 `394e38f15dd14f721385d5a5ee694ed47ed0447e7727bd49885780b0d7c2a67b`
  - disc9 `a31876e00322e5e9a9bede9053c49626fed56aa9a72f97aa3b370f4d1e5d20a7`
  - disc10 `24bece6af5b7076c3da8a4dceff18ab3cafaa13d07fc5ce6ae419b42bf25edc6`
  - disc11 `3e3023b7a229fcc04b830acb7ffd0a2625c15ed3183b2623f429c0e95122b12e`
  - disc12 `b0189de4bd922148a7a7956d8d3056278f0420f523a264d7a5cf799640cacacd`
- **License / terms of use:** OASIS Data Use Agreement. Access requires registration at oasis-brains.org; the agreement prohibits attempting to establish the identity of, or contact, any participant. Cite as: Marcus, D.S. et al. (2007), "Open Access Series of Imaging Studies (OASIS): Cross-Sectional MRI Data in Young, Middle Aged, Nondemented, and Demented Older Adults," *Journal of Cognitive Neuroscience* 19(9):1498–1507, DOI 10.1162/jocn.2007.19.9.1498.
- **Size / n rows / n subjects:** **Full release since 2026-11-15:** 436 sessions across 416 subjects (416 MR1 + 20 MR2 repeat sessions), 48 GB, matching the 436 rows of `oasis_cross-sectional.xlsx` (235 subjects have a CDR: 0 → 135, 0.5 → 70, 1 → 28, 2 → 2). Before that date only disc 1 was present: 148 raw MPRAGE acquisitions, 39 subjects, 39 sessions. Experiments 002–005 as currently reported use the disc-1 subset.
- **Checksum (sha256):** **Full release (2026-11-15): `1805103bf2163a12dd0957a29954eafd1b9e018feeedc21f89119d0908358fed`** (1,688 raw acquisitions). The disc-1-only digest was `94f27e1248b6e2ca4e8040665339aba06816279f2a02d0a1029d5673f20c1684`. Either is the dataset-level digest computed by `leakaudit.data.hashing.dataset_digest` over every raw file's own sha256 (see `leakaudit/data/build_inventory.py`); reproducible by rerunning `python -m leakaudit.data.build_inventory --dataset oasis1` and matches `data/processed/oasis1/imaging_inventory.csv`'s `dataset_digest` column.
- **Grouping key:** `subject_id` — derived from the session folder name (`OAS1_NNNN_MRy`), stripped of its `_MRy` session suffix. A session identifier alone would conflate two sessions of the same subject; see `scan_oasis.py`'s module docstring.
- **Temporal key:** None. No acquisition-date field is present in the raw files or the clinical spreadsheet; L4 (temporal leakage) is out of scope for this dataset per `docs/methodology.md` §3.
- **Known issues:** (Resolved 2026-11-15: the full 416-subject release is now present; previously only disc 1.) M0, M1 and D_ref were rebuilt on the full release the same day (decision 0005); the disc-1 versions are at git commit `d5a834c`. 61 of 436 sessions have 3, 5 or 6 raw acquisitions instead of 4 (M0 validation warning). In disc 1, 8 of the 39 sessions have 3 raw MPRAGE acquisitions instead of the usual 4 (`OAS1_0007_MR1`, `OAS1_0015_MR1`, `OAS1_0016_MR1`, `OAS1_0020_MR1`, `OAS1_0026_MR1`, `OAS1_0034_MR1`, `OAS1_0038_MR1`, `OAS1_0039_MR1`). Of the 39 imaged subjects, only 25 have a non-null CDR label in the clinical spreadsheet.
- **Fetch command:** No automated fetch script exists in this repository. OASIS-1 requires registration at oasis-brains.org and is retrieved via NITRC-IR/XNAT; the exact interactive steps used to populate `data/raw/oasis1/` were not recorded.

## kaggle_alzheimer_4class

- **Source URL:** **Not confirmed with certainty.** File-count and per-class-ratio evidence (see below) is consistent with a corpus built by merging a widely-mirrored ~6,400-image base dataset (commonly listed on Kaggle as "Alzheimer's Dataset (4 class of Images)," e.g. `kaggle.com/datasets/tourist55/alzheimers-dataset-4-class-of-images` and near-identical re-uploads by other users) with at least one augmented/expanded variant and a third batch of images following a distinct "indexed export" naming pattern not seen in any single candidate dataset checked. No single Kaggle listing matching this repository's exact 44,000-file composition and filename mix was found. **This field must be confirmed by whoever originally downloaded this data; do not treat the candidates above as verified.**
- **Retrieved on:** Not recorded at download time. The earliest raw-file modification timestamp observed in `data/raw/kaggle_alzheimer_4class/` is 2024-06-26, offered as a lower-bound proxy only.
- **License / terms of use:** Not confirmed — depends on which exact upload(s) this corpus derives from (see Source URL). Kaggle-hosted medical-image derivatives of this kind are commonly distributed under CC0 or CC-BY variants, but this has not been verified against the actual, unconfirmed source.
- **Size / n rows / n subjects:** 44,000 images across 4 classes: NonDemented=12,800, VeryMildDemented=11,200, MildDemented=10,000, ModerateDemented=10,000. No patient/subject count is derivable — see Grouping key.
- **Checksum (sha256):** `0ea29717e256ba5ec336d69724dd3986c1c8e102e00968559b9855697e35247b` — the dataset-level digest computed by `leakaudit.data.hashing.dataset_digest` over every raw file's own sha256; reproducible by rerunning `python -m leakaudit.data.build_inventory --dataset kaggle_alzheimer_4class` and matches `data/processed/kaggle_alzheimer_4class/inventory.csv`'s `dataset_digest` column.
- **Grouping key:** **Recovered by cross-corpus linking (2026-11-15; `docs/decisions/0003-kaggle-corpus-is-linkable-to-oasis1.md`).** No identifier is present *in the files* (filenames are UUIDs, `aug_` tags, or a numeric "indexed export" pattern). But all 6,400 176×208 originals match OASIS-1 T88 axial slices (MR1, z 71–102) of exactly 200 subjects, with 6,406/6,406 class labels agreeing with CDR. 4,845 augmented copies inherit a subject through fuzzy clusters (99.98% label agreement). Output: `data/processed/kaggle_alzheimer_4class/subject_assignments.csv`. The previous "None / undecidable for L3" entry is superseded.
- **Temporal key:** None. No EXIF or other date metadata is present in the image files; out of scope for L4 per `docs/methodology.md` §3.
- **Known issues:** No patient identifier at all (see Grouping key — this is the dataset's most consequential property for this project, not a defect to fix). Exact-duplicate content: 462 of 44,000 files. Near-duplicate (256-bit perceptual hash, exact-equality clustering) content: 1,386 clusters covering 3,549 images (8.07%); every cluster confined to a single class label. This entry previously stated 1,375 clusters / 4,058 images and claimed that figure was "verified live" — it was not; see `docs/decisions/0001-correct-kaggle-near-duplicate-statistics.md` for the investigation and evidence (three independent real-data snapshots across this project's full history, from 12 minutes after the dataset was first built through today, all agree on 1,386/3,549).
- **Fetch command:** No automated fetch script exists in this repository, and none can be written responsibly until Source URL is confirmed.

---

*(All datasets used in this repository are now registered above.)*

## kaggle_alzheimer_mirror_trainTest

- **Source URL:** Not confirmed. A Kaggle upload of "Alzheimer's Dataset (4 class of Images)" with top folder `Alzheimer_s Dataset/{train,test}/{class}/`, downloaded by the project author as `archive.zip`. It is *not* the 5,121/1,279-split release (`tourist55/...`): here train and test each hold all 6,400 images.
- **Retrieved on:** 2026-11-15. Archive `archive.zip` sha256 `43012e66d4aa0086446ee07af3b4ec0b05f0a18660c0b74fe19c9a670a560a30` (59 MB, 12,800 files). Extracted unchanged into `data/raw/kaggle_alzheimer_mirror_trainTest/`. A second download the author identified as `tourist55/alzheimers-dataset-4-class-of-images` (folder `~/Downloads/Alzheimer_s Dataset`, 2026-11-15) is **byte-identical** to this archive (12,800/12,800 files, same paths). **Pending confirmation**: tourist55 is widely described as 176×208 with a 5,121/1,279 train/test split, which matches the originals in `kaggle_alzheimer_4class`, not this 128×128, 6,400/6,400 copy. Until the dataset page URL and version are confirmed, this source attribution is unverified.
- **License / terms of use:** Not confirmed (see Source URL).
- **Size / n rows / n subjects:** 12,800 JPEGs at 128×128: train 6,400 + test 6,400, each with NonDemented 3,200 / VeryMildDemented 2,240 / MildDemented 896 / ModerateDemented 64. **200 OASIS-1 subjects × 32 slices**, recovered by cross-linking (12,800/12,800 linked; labels agree with CDR 12,800/12,800).
- **Checksum (sha256):** archive digest above. No M0 inventory has been built for this mirror yet.
- **Grouping key:** OASIS-1 subject id recovered by `build_oasis_crosslink --images-dir` (decision 0004). Output: `data/processed/kaggle_alzheimer_mirror_trainTest/oasis_crosslink{.csv,_summary.json}`.
- **Temporal key:** None.
- **Known issues:** **The shipped `test` folder is a byte-for-byte copy of `train`: 6,400/6,400 test files are identical to the same-named train file.** Any result reported on this mirror's test split measures training-set accuracy. The images are resized to 128×128 from the 176×208 originals, so they are not byte- or pixel-identical to the 176×208 copies in `kaggle_alzheimer_4class`.
- **Fetch command:** None (manual Kaggle download).

## kaggle_brain_tumor

- **Source URL:** Author-identified as the Kaggle "Brain Tumor MRI Dataset" (glioma / meningioma / pituitary / no tumor). Exact dataset page and version not recorded; several uploads share this name with different split sizes.
- **Retrieved on:** 2026-11-15 (folder `~/Downloads/archive (1) 3`), copied unchanged into `data/raw/kaggle_brain_tumor/{Training,Testing}`.
- **License / terms of use:** Not confirmed.
- **Size / n rows / n subjects:** 7,200 images: Training 5,600 (1,400 per class), Testing 1,600 (400 per class). 447 distinct image sizes (5,014 at 512×512), mixed RGB/L. No patient identifier.
- **Checksum (sha256):** dataset digest over sorted `relpath:sha256` lines: `618797a1e4d26f9738ed0e5457a0adf2fc0cd1349d1d248fe73b72f2bc525b33`.
- **Grouping key:** None shipped. Patient recovery would require cross-linking to a source corpus with ids (e.g. Figshare, Cheng et al.).
- **Temporal key:** None.
- **Known issues:** No exact duplicates cross Training/Testing, but **453/1,600 test images (28.3%) are near-duplicates of training images**, 339 of them in the notumor class. 2 near-duplicate groups carry conflicting labels (experiment 009).
- **Fetch command:** None (manual Kaggle download).
