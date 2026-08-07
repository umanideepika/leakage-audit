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
- **Retrieved on:** Not recorded at download time. The earliest raw-file modification timestamp observed in `data/raw/oasis1/` is 2006-07-13, but this is the scan/archival date embedded in the distributed files, not this project's download date — treat it as a lower bound, not a retrieval date.
- **License / terms of use:** OASIS Data Use Agreement. Access requires registration at oasis-brains.org; the agreement prohibits attempting to establish the identity of, or contact, any participant. Cite as: Marcus, D.S. et al. (2007), "Open Access Series of Imaging Studies (OASIS): Cross-Sectional MRI Data in Young, Middle Aged, Nondemented, and Demented Older Adults," *Journal of Cognitive Neuroscience* 19(9):1498–1507, DOI 10.1162/jocn.2007.19.9.1498.
- **Size / n rows / n subjects:** 148 raw MPRAGE acquisitions across 39 subjects and 39 sessions in `data/raw/oasis1/` (a subset of the full OASIS-1 cohort of 416 subjects; see Known issues). 436 rows in the accompanying clinical spreadsheet (`oasis_cross-sectional.xlsx`), of which 39 have corresponding imaging in this subset.
- **Checksum (sha256):** `94f27e1248b6e2ca4e8040665339aba06816279f2a02d0a1029d5673f20c1684` — the dataset-level digest computed by `leakaudit.data.hashing.dataset_digest` over every raw file's own sha256 (see `leakaudit/data/build_inventory.py`); reproducible by rerunning `python -m leakaudit.data.build_inventory --dataset oasis1` and matches `data/processed/oasis1/imaging_inventory.csv`'s `dataset_digest` column.
- **Grouping key:** `subject_id` — derived from the session folder name (`OAS1_NNNN_MRy`), stripped of its `_MRy` session suffix. A session identifier alone would conflate two sessions of the same subject; see `scan_oasis.py`'s module docstring.
- **Temporal key:** None. No acquisition-date field is present in the raw files or the clinical spreadsheet; L4 (temporal leakage) is out of scope for this dataset per `docs/methodology.md` §3.
- **Known issues:** Only 39 of the full OASIS-1 cohort's 416 subjects have imaging present in `data/raw/oasis1/` — this project uses a subset, not the full public release. 8 of the 39 sessions have 3 raw MPRAGE acquisitions instead of the usual 4 (`OAS1_0007_MR1`, `OAS1_0015_MR1`, `OAS1_0016_MR1`, `OAS1_0020_MR1`, `OAS1_0026_MR1`, `OAS1_0034_MR1`, `OAS1_0038_MR1`, `OAS1_0039_MR1`). Of the 39 imaged subjects, only 25 have a non-null CDR label in the clinical spreadsheet.
- **Fetch command:** No automated fetch script exists in this repository. OASIS-1 requires registration at oasis-brains.org and is retrieved via NITRC-IR/XNAT; the exact interactive steps used to populate `data/raw/oasis1/` were not recorded.

## kaggle_alzheimer_4class

- **Source URL:** **Not confirmed with certainty.** File-count and per-class-ratio evidence (see below) is consistent with a corpus built by merging a widely-mirrored ~6,400-image base dataset (commonly listed on Kaggle as "Alzheimer's Dataset (4 class of Images)," e.g. `kaggle.com/datasets/tourist55/alzheimers-dataset-4-class-of-images` and near-identical re-uploads by other users) with at least one augmented/expanded variant and a third batch of images following a distinct "indexed export" naming pattern not seen in any single candidate dataset checked. No single Kaggle listing matching this repository's exact 44,000-file composition and filename mix was found. **This field must be confirmed by whoever originally downloaded this data; do not treat the candidates above as verified.**
- **Retrieved on:** Not recorded at download time. The earliest raw-file modification timestamp observed in `data/raw/kaggle_alzheimer_4class/` is 2024-06-26, offered as a lower-bound proxy only.
- **License / terms of use:** Not confirmed — depends on which exact upload(s) this corpus derives from (see Source URL). Kaggle-hosted medical-image derivatives of this kind are commonly distributed under CC0 or CC-BY variants, but this has not been verified against the actual, unconfirmed source.
- **Size / n rows / n subjects:** 44,000 images across 4 classes: NonDemented=12,800, VeryMildDemented=11,200, MildDemented=10,000, ModerateDemented=10,000. No patient/subject count is derivable — see Grouping key.
- **Checksum (sha256):** `0ea29717e256ba5ec336d69724dd3986c1c8e102e00968559b9855697e35247b` — the dataset-level digest computed by `leakaudit.data.hashing.dataset_digest` over every raw file's own sha256; reproducible by rerunning `python -m leakaudit.data.build_inventory --dataset kaggle_alzheimer_4class` and matches `data/processed/kaggle_alzheimer_4class/inventory.csv`'s `dataset_digest` column.
- **Grouping key:** None — no patient/subject identifier is derivable from the files (verified by direct inspection: filenames are UUIDs, `aug_`-prefixed augmentation tags, or a numeric "indexed export" pattern, none of which link to a patient). Undecidable for L3 per `docs/methodology.md` §5, §8.
- **Temporal key:** None. No EXIF or other date metadata is present in the image files; out of scope for L4 per `docs/methodology.md` §3.
- **Known issues:** No patient identifier at all (see Grouping key — this is the dataset's most consequential property for this project, not a defect to fix). Exact-duplicate content: 462 of 44,000 files. Near-duplicate (256-bit perceptual hash, exact-equality clustering) content: 1,386 clusters covering 3,549 images (8.07%); every cluster confined to a single class label. This entry previously stated 1,375 clusters / 4,058 images and claimed that figure was "verified live" — it was not; see `docs/decisions/0001-correct-kaggle-near-duplicate-statistics.md` for the investigation and evidence (three independent real-data snapshots across this project's full history, from 12 minutes after the dataset was first built through today, all agree on 1,386/3,549).
- **Fetch command:** No automated fetch script exists in this repository, and none can be written responsibly until Source URL is confirmed.

---

*(All datasets used in this repository are now registered above.)*
