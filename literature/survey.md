# Literature Survey

Comparison table of reviewed papers. Every paper with a note in `notes/` has a row here.

| Citation key | Year | Venue | Domain | Leakage type addressed | Detection method | Datasets | Code available | Relevance to LeakAudit |
|---|---|---|---|---|---|---|---|---|
| young2025leakage | 2025 | Diagnostics | Alzheimer's / medical imaging | Group/subject leakage (field-level audit) | Manual audit: three-tier risk stratification of published methodology | ADNI, AIBL, OASIS, MIRIAD | No (review, not a tool) | Defines the field-level gap; does not cover the Kaggle dataset LeakAudit audits |
| yagis2021effect | 2021 | Scientific Reports | Alzheimer's + Parkinson's / neuroimaging | Group/subject leakage (slice- vs. subject-level split) | Performance-gap analysis, incl. a randomized-label positive control | OASIS, ADNI, PPMI, local PD (Versilia) | Not stated in fetched summary | Closest comparable prior result; same dataset (OASIS) as LeakAudit's experiments 002 and 003 |
| wen2020convolutional | 2020 (2019 preprint) | Medical Image Analysis | Alzheimer's / medical imaging | Field-wide audit (unspecified per-paper mechanisms) | Manual audit + reproducible reimplementation (Clinica) | ADNI, AIBL, OASIS | Yes (Clinica, open-source) | Foundational reproducibility precedent; split-discipline template |
| kapoor2023leakage | 2023 | Patterns | General ML (17 fields) | 8-type general taxonomy | Survey / taxonomy, no single detection method | None (survey) | No (survey) | Broader taxonomy LeakAudit's 6-type taxonomy should be checked against |
| rosenblatt2024connectome | 2024 | Nature Communications | Neuroimaging (connectomes) | Feature-selection, covariate, and subject leakage | Factorial pipeline-configuration comparison (400+ pipelines) | 4 large connectome datasets | Not stated in fetched summary | Confirms L1b/L3-shaped leakage dominates; corroborates LeakAudit's small-sample power problem |
| priyanka2026patientaware | 2026 | Frontiers in Digital Health | Breast cancer histopathology | Group/subject leakage | Patient-aware 5-fold CV + formal significance testing (paired t-test, Wilcoxon, Bonferroni) | BreaKHis (82 patients) | Not stated in fetched summary | Template for "does model ranking survive a correct split?" (see experiment 004) |
| sasse2025leakage | 2025 | Journal of Big Data | General ML | Not yet reviewed (full text not fetched) | Not yet reviewed | Not yet reviewed | Not stated | Likely taxonomy comparison point; **note incomplete, do not cite yet** |
| lincoln2025xdementnet | 2025 | arXiv | Alzheimer's MRI | None (uses image split) | n/a | Kaggle AD 6,400, OASIS, ADNI | Not checked | Quotes the corpus description: 2/28/70/100 subjects × 32 slices, source unnamed |
| ramnarain2026cross | 2026 | MAKE | Alzheimer's MRI | Cross-cohort generalisation | Subject-level for ADNI/OASIS; image-level for Kaggle | ADNI, OASIS, Kaggle | Not checked | Shows the field still treats Kaggle as unsplittable by subject |
| sifat2026multimodal | 2026 | arXiv | Alzheimer's MRI | Subject leakage | Subject IDs from slice captions | Different Kaggle OASIS-1 redistribution (86k slices) | Not checked | Distinct corpus; slice 99.19% vs subject 79.25% |
| vangala2026scores | 2026 | arXiv | Brain-tumor MRI | Duplicate, patient, source–label | NCC ≥ 0.98, figshare PID recovery, header probe | Nickparvar, SARTAJ, Navoneel, Kermany CXR | "will be made available" | **Precedes our exp. 009**: 460/1600 (28.75%) vs our 453 (28.3%) |
| uddin2026brain | 2026 | J Imaging Inform Med | Brain-tumor MRI | Duplicate + cross-dataset overlap | pHash + SSIM; ResNet-50 embeddings; blinded review | 7 brain-tumor datasets | Not checked | Second concurrent brain-tumor audit (abstract read only) |
| li2026identity | 2026 | arXiv | Neuroimaging repositories | Identity duplication | Subject-level matching | National-scale repositories | Not checked | Background: identity matching as an audit tool (title/references only read) |
| kaufman2012leakage | 2012 | ACM TKDD | General ML | Leakage formalization | n/a | n/a | n/a | Background (metadata verified via Crossref) |
| saeb2017need | 2017 | GigaScience | Clinical ML | Record-wise vs subject-wise CV | n/a | n/a | n/a | Background (metadata verified via Crossref) |
| roberts2021pitfalls | 2021 | Nat Mach Intell | COVID imaging | Pitfalls incl. duplicates/splits | Systematic review | n/a | n/a | Background (metadata verified via Crossref) |
| varoquaux2022failures | 2022 | npj Digit Med | Medical imaging | Methodological failures | Review | n/a | n/a | Background (metadata verified via Crossref) |
| tampu2022inflation | 2022 | Sci Data | OCT | Image- vs volume-level split | Controlled comparison | OCT | n/a | Background (metadata verified via Crossref) |
| shim2021inflated | 2021 | Sci Rep | Neuropsychiatry | Feature-selection leakage | Controlled comparison | n/a | n/a | Background (metadata verified via Crossref) |
| barz2020cifair | 2020 | J Imaging | Natural images | Train/test near-duplicates | Feature-space duplicate search | CIFAR | n/a | Background (metadata verified via Crossref) |
| recht2019imagenet | 2019 | ICML | Natural images | Test-set reuse | New test set | ImageNet | n/a | Background (metadata verified via arXiv) |
| oakdenrayner2020exploring | 2020 | Acad Radiol | Medical imaging | Label/provenance problems | Expert review | ChestX-ray14 etc. | n/a | Background (metadata verified via Crossref) |
| gebru2021datasheets / paullada2021data | 2021 | CACM / Patterns | Dataset documentation | n/a | n/a | n/a | n/a | Background (metadata verified via Crossref) |
| zhang2021understanding / geirhos2020shortcut / zech2018variable / degrave2021shortcuts | 2018–2021 | CACM / NMI / PLOS Med | Memorization and shortcuts | n/a | n/a | n/a | n/a | Background (metadata verified via Crossref) |
| wachinger2015brainprint / schwarz2019identification | 2015 / 2019 | NeuroImage / NEJM | MRI re-identification | n/a | n/a | n/a | n/a | Background (metadata verified via Crossref) |
| cheng2015brain | 2015 | PLOS ONE | Brain-tumor MRI | n/a | n/a | figshare brain tumor | n/a | Dataset source (metadata verified via Crossref) |
| efron1987better / dietterich1998approximate | 1987 / 1998 | JASA / Neural Comput | Statistics | n/a | n/a | n/a | n/a | Methods (metadata verified via Crossref) |

## Column definitions

- **Leakage type addressed:** e.g. target leakage, train/test contamination,
  preprocessing before the split, group/subject leakage, temporal leakage,
  duplicate records.
- **Detection method:** how the paper finds leakage, if at all: manual audit,
  performance-gap analysis, statistical test, automated tooling.
- **Relevance to LeakAudit:** defines a leakage type we test, provides a
  baseline, provides a dataset, contradicts our hypothesis, or background only.

## Verification status

Rows with a note in `notes/` have a checked DOI, and their key claims were
taken from the source and quoted with attribution in the note. The exception is
`sasse2025leakage`: it exists and its year is 2025 (a secondary source gave
2023), but its full text has not been read, so its row is a placeholder.

Rows marked "metadata verified" have DOI, title and venue checked against
Crossref or arXiv, but their full text was not read. Cite them only for general
claims.

About 44 further candidate papers were screened but not read. None of them is
cited until it has been checked and given a note.

## Gaps identified

1. **The Kaggle Alzheimer's slice dataset is missing from the leakage-audit
   literature.** `young2025leakage`, the most recent on-topic scoping review,
   covers ADNI/AIBL/OASIS/MIRIAD and does not analyze it. As distributed, the
   corpus carries no patient or subject identifier (`docs/methodology.md` §5,
   L3), so a patient-wise re-audit could not be done from the release alone.
   LeakAudit later linked the images to OASIS-1 subjects by content matching
   (`docs/decisions/0003-kaggle-corpus-is-linkable-to-oasis1.md`).

2. **Leakage-effect estimates in this literature come without uncertainty
   quantification.** `yagis2021effect` reports point estimates of inflation
   (+30% OASIS, +29% ADNI, +48% PPMI, +55% local PD) with no confidence
   interval or significance test. `young2025leakage`'s risk tiers are
   categorical bins, not an estimator with an interval. LeakAudit's
   difference-in-differences estimator with BCa bootstrap intervals
   (`evaluation/estimator.py`, `evaluation/bootstrap.py`) addresses this. Its
   first run on OASIS-1 disc 1 (`experiments/002-subject-wise-split/`, 21
   working-set subjects) was underpowered: every interval at severity > 0
   contained zero. `rosenblatt2024connectome` finds that small datasets
   amplify the effects of leakage, which makes this an expected property of
   small-cohort leakage studies rather than a defect of the implementation.

3. **Open question:** whether inflation reported in the Kaggle-dataset
   literature comes from subject leakage specifically or from confounders such
   as class-imbalance correction or slice and augmentation redundancy.
   LeakAudit measured Kaggle's augmentation and near-duplicate structure
   separately (`docs/methodology.md` §5, L2); separating that from subject
   leakage is not yet resolved here.

## Prior reports that the Kaggle corpus is OASIS-1

Searched the web, arXiv/PubMed, GitHub and Kaggle (2026-11-20) for prior
reports that the Kaggle AD corpus comes from OASIS-1:

1. The corpus description already gave 200 subjects × 32 slices
   (2/28/70/100) without naming the source (quoted by lincoln2025xdementnet).
2. No paper was found that names OASIS-1 as the parent of this
   6,400/44,000-image corpus or releases a subject map. Peer-reviewed work in
   Oct 2026 still splits it by image (ramnarain2026cross).
3. The brain-tumor case study (experiment 009) is preceded by vangala2026scores
   and uddin2026brain.

## Published results on the audited corpus

Searched PubMed Central and arXiv (2026-11-21) for studies that train on the
Kaggle 4-class Alzheimer corpus (6,400 originals) or its 33,984-image augmented
release, and read each study's evaluation protocol in full text. Excluded:
studies on the different 86k-slice Kaggle OASIS redistribution (e.g.
10.3390/healthcare11202763, 10.3390/diagnostics15060789, arXiv 2602.00956), and
studies whose corpus could not be identified (10.1038/s41598-025-86635-2,
"5,000 images"; 10.3390/jimaging10060141; 10.3389/fonc.2024.1501742). This is a
sample, not a systematic review.

| Key | Venue | Images | Acc. | Protocol |
|---|---|---|---|---|
| sharma2022inception | Front Comput Neurosci 2022 | 6,200 originals | 94.92 | shipped train/test folders (717/52/2560/... train) |
| salehi2023lstm | Bioengineering 2023 | originals, ND vs VMD | 98.62 | shipped folders; says "200 subjects, 32 slices each" |
| abdelaziz2024secnn | Front AI 2024 | tourist55, 6,400 | 99.89 | shipped 5,121/1,279 folders + SMOTE on train |
| ahamed2025hybrid | Sci Rep 2025 | 6,400 | 99.45 | 80/20 with exactly the shipped counts; claims leakage safeguards |
| alruily2025ensemble | PLOS ONE 2025 | 6,400 (Dubey) | 97.93 | random 80/10/10; SMOTE also on test set |
| lincoln2025xdementnet | arXiv 2025 | 6,400 | 99.66 | random 85/15 |
| habeb2026ensemble | Bioengineering 2026 | 6,400 | 94.47 | slice-level stratified 5-fold CV; acknowledges no subject IDs |
| kaur2025ensemble | Front Med 2025 | 33,984 augmented | 99.32 | random 80/10/10; acknowledges image-level split |
| yaqoob2024resnet | Front Comput Neurosci 2024 | originals → 3,200/class augmented | 99.9 | augmentation before 50/50 split |
| javid2024early | arXiv 2024 | 6,400 → SMOTE 12,800 | 98.67 | SMOTE before 80/10/10 split |
| khan2026neurocst | Front Comput Neurosci 2026 | 33,984 + 6,400 | 98.4–98.6 | Case 1: train on augmented copies, test on originals; acknowledges no subject IDs |

Metadata (authors, venue, volume, article number) are from Crossref
(2026-11-21), except javid2024early, which is from arXiv.
