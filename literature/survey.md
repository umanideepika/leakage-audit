# Literature Survey

Master comparison table. Every paper with a note in `notes/` gets a row here.
This table is the skeleton of the related-work section.

| Citation key | Year | Venue | Domain | Leakage type addressed | Detection method | Datasets | Code available | Relevance to LeakAudit |
|---|---|---|---|---|---|---|---|---|
| young2025leakage | 2025 | Diagnostics | Alzheimer's / medical imaging | Group/subject leakage (field-level audit) | Manual audit — three-tier risk stratification of published methodology | ADNI, AIBL, OASIS, MIRIAD | No (review, not a tool) | Defines the field-level gap; confirmed not to cover the Kaggle dataset LeakAudit uses |
| yagis2021effect | 2021 | Scientific Reports | Alzheimer's + Parkinson's / neuroimaging | Group/subject leakage (slice- vs. subject-level split) | Performance-gap analysis, incl. a randomized-label positive control | OASIS, ADNI, PPMI, local PD (Versilia) | Not stated in fetched summary | Closest directly comparable prior result — same dataset (OASIS) as LeakAudit's real experiment |
| wen2020convolutional | 2020 (2019 preprint) | Medical Image Analysis | Alzheimer's / medical imaging | Field-wide audit (unspecified per-paper mechanisms) | Manual audit + reproducible reimplementation (Clinica) | ADNI, AIBL, OASIS | Yes (Clinica, open-source) | Foundational reproducibility precedent; split-discipline template |
| kapoor2023leakage | 2023 | Patterns | General ML (17 fields) | 8-type general taxonomy | Survey / taxonomy, no single detection method | None (survey) | No (survey) | Broader taxonomy LeakAudit's 6-type taxonomy should be checked against |
| rosenblatt2024connectome | 2024 | Nature Communications | Neuroimaging (connectomes) | Feature-selection, covariate, and subject leakage | Factorial pipeline-configuration comparison (400+ pipelines) | 4 large connectome datasets | Not stated in fetched summary | Confirms L1b/L3-shaped leakage dominates; corroborates LeakAudit's small-sample power problem |
| priyanka2026patientaware | 2026 | Frontiers in Digital Health | Breast cancer histopathology | Group/subject leakage | Patient-aware 5-fold CV + formal significance testing (paired t-test, Wilcoxon, Bonferroni) | BreaKHis (82 patients) | Not stated in fetched summary | Template for "does model ranking survive a correct split?" — LeakAudit currently tests only one model family |
| sasse2025leakage | 2025 | Journal of Big Data | General ML | Not yet reviewed (full text not fetched) | Not yet reviewed | Not yet reviewed | Not stated | Likely taxonomy comparison point — **note incomplete, do not cite yet** |
| isler2026splitguard | 2026 | Code repo, manuscript under review | Alzheimer's MRI | Subject/near-duplicate/longitudinal leakage | Content matching + component-safe splitting (per repo description) | Kaggle AD, OASIS-1, ADNI | Repo now 404 | **Concurrent work — same Kaggle→OASIS-1 finding**; only the repo description was seen |
| lincoln2025xdementnet | 2025 | arXiv | Alzheimer's MRI | None (uses image split) | — | Kaggle AD 6,400, OASIS, ADNI | Not checked | Quotes the corpus description: 2/28/70/100 subjects × 32 slices, source unnamed |
| ramnarain2026cross | 2026 | MAKE | Alzheimer's MRI | Cross-cohort generalisation | Subject-level for ADNI/OASIS; image-level for Kaggle | ADNI, OASIS, Kaggle | Not checked | Shows the field still treats Kaggle as unsplittable by subject |
| sifat2026multimodal | 2026 | arXiv | Alzheimer's MRI | Subject leakage | Subject IDs from slice captions | Different Kaggle OASIS-1 redistribution (86k slices) | Not checked | Distinct corpus; slice 99.19% vs subject 79.25% |
| vangala2026scores | 2026 | arXiv | Brain-tumor MRI | Duplicate, patient, source–label | NCC ≥ 0.98, figshare PID recovery, header probe | Nickparvar, SARTAJ, Navoneel, Kermany CXR | "will be made available" | **Precedes our exp. 009**: 460/1600 (28.75%) vs our 453 (28.3%) |
| uddin2026brain | 2026 | J Imaging Inform Med | Brain-tumor MRI | Duplicate + cross-dataset overlap | pHash + SSIM; ResNet-50 embeddings; blinded review | 7 brain-tumor datasets | Not checked | Second concurrent brain-tumor audit (abstract read only) |
| li2026identity | 2026 | arXiv | Neuroimaging repositories | Identity duplication | Subject-level matching | National-scale repositories | Not checked | Background: identity matching as an audit tool (title/references only read) |
| kaufman2012leakage | 2012 | ACM TKDD | General ML | Leakage formalization | — | — | — | Background (metadata verified via Crossref) |
| saeb2017need | 2017 | GigaScience | Clinical ML | Record-wise vs subject-wise CV | — | — | — | Background (metadata verified via Crossref) |
| roberts2021pitfalls | 2021 | Nat Mach Intell | COVID imaging | Pitfalls incl. duplicates/splits | Systematic review | — | — | Background (metadata verified via Crossref) |
| varoquaux2022failures | 2022 | npj Digit Med | Medical imaging | Methodological failures | Review | — | — | Background (metadata verified via Crossref) |
| tampu2022inflation | 2022 | Sci Data | OCT | Image- vs volume-level split | Controlled comparison | OCT | — | Background (metadata verified via Crossref) |
| shim2021inflated | 2021 | Sci Rep | Neuropsychiatry | Feature-selection leakage | Controlled comparison | — | — | Background (metadata verified via Crossref) |
| barz2020cifair | 2020 | J Imaging | Natural images | Train/test near-duplicates | Feature-space duplicate search | CIFAR | — | Background (metadata verified via Crossref) |
| recht2019imagenet | 2019 | ICML | Natural images | Test-set reuse | New test set | ImageNet | — | Background (metadata verified via arXiv) |
| oakdenrayner2020exploring | 2020 | Acad Radiol | Medical imaging | Label/provenance problems | Expert review | ChestX-ray14 etc. | — | Background (metadata verified via Crossref) |
| gebru2021datasheets / paullada2021data | 2021 | CACM / Patterns | Dataset documentation | — | — | — | — | Background (metadata verified via Crossref) |
| zhang2021understanding / geirhos2020shortcut / zech2018variable / degrave2021shortcuts | 2018–2021 | CACM / NMI / PLOS Med | Memorization and shortcuts | — | — | — | — | Background (metadata verified via Crossref) |
| wachinger2015brainprint / schwarz2019identification | 2015 / 2019 | NeuroImage / NEJM | MRI re-identification | — | — | — | — | Background (metadata verified via Crossref) |
| cheng2015brain | 2015 | PLOS ONE | Brain-tumor MRI | — | — | figshare brain tumor | — | Dataset source (metadata verified via Crossref) |
| efron1987better / dietterich1998approximate | 1987 / 1998 | JASA / Neural Comput | Statistics | — | — | — | — | Methods (metadata verified via Crossref) |

## Column definitions

- **Leakage type addressed** — e.g. target leakage, train/test contamination,
  preprocessing-before-split, group/subject leakage, temporal leakage, duplicate records.
- **Detection method** — how the paper finds leakage, if at all: manual audit,
  performance gap analysis, statistical test, automated tooling.
- **Relevance to LeakAudit** — one of: *defines a leakage type we test*,
  *provides a baseline*, *provides a dataset*, *contradicts our hypothesis*,
  *background only*.

## Verification status

Six of the seven rows above are fully verified against real sources (DOI
checked, key claims fetched from the source and quoted with attribution in
their `notes/` file). `sasse2025leakage` exists and its year has been
corrected from a submitted "2023" to the actual 2025, but its content has not
yet been fetched and read — its row is a placeholder, not a reviewed entry.

A larger candidate list (~44 further papers) was submitted alongside these
seven and is preserved verbatim, with per-entry verification notes, in
`literature/intake-2026-08-05-unverified.md`. One entry in that list —
"Alshammari et al. 2026, MCND-ComputeNet++" — could not be found under
targeted search by title, distinctive model name, or author+venue+method
combination, and is flagged there as likely fabricated. Per this project's
own rule ("do not paraphrase from memory when writing the paper — cite from
the quotes captured in the note"), none of the remaining ~43 unverified
entries may be cited until each is individually checked and given a real
note here.

## Gaps identified

Two gaps are now independently corroborated by both the submitted review and
LeakAudit's own prior real-data investigation (`docs/methodology.md` §5, L3;
the M0 dataset-inspection findings), which strengthens them beyond either
source alone:

1. **The popular Kaggle Alzheimer's slice dataset is absent from the
   leakage-audit literature, and LeakAudit's own investigation shows why it
   may be structurally, not just conventionally, absent.** `young2025leakage`
   — the most current and directly on-topic scoping review — explicitly
   audits ADNI/AIBL/OASIS/MIRIAD and does not analyze the Kaggle dataset.
   LeakAudit's own M0 dataset inspection independently found the Kaggle
   corpus carries no patient/subject identifier at all (confirmed by direct
   inspection, not inference — see `docs/methodology.md` §5's L3 discussion
   and §8's `undecidable` verdict for Kaggle). A field-level audit of this
   dataset under a correct patient-wise split is not merely missing from the
   literature; as distributed, it may not be reconstructable at all. This is
   a stronger and more specific claim than "nobody has done this yet," and it
   is the reason LeakAudit's own frozen methodology restricts real
   subject-level quantification to OASIS-1.

2. **Leakage-effect estimates in this literature are not accompanied by
   uncertainty quantification.** `yagis2021effect` reports point inflation
   estimates (+30% OASIS, +29% ADNI, +48% PPMI, +55% local PD) with no
   confidence interval or significance test on the inflation itself.
   `young2025leakage`'s risk tiers are categorical bins, not a continuous,
   interval-bearing estimator. This is the gap LeakAudit's own
   difference-in-differences estimator plus BCa bootstrap machinery
   (`evaluation/estimator.py`, `evaluation/bootstrap.py`) is built to close —
   but LeakAudit's own real run (`experiments/002-subject-wise-split/`)
   has not yet closed it convincingly: at n=21 working-set subjects, every
   interval at severity > 0 contains zero. `rosenblatt2024connectome`'s
   finding that "small datasets exacerbate the effects of leakage" is
   independent, published corroboration that this is an expected property of
   small-cohort leakage studies, not a defect specific to LeakAudit's
   implementation — worth citing directly when this limitation is written up.

A third, unresolved question from the submitted review, not yet checked
against either the literature or LeakAudit's own data: whether reported
inflation in the Kaggle-dataset tutorial literature is attributable to
patient/subject leakage specifically, versus confounded factors like
class-imbalance correction or slice/augmentation redundancy. LeakAudit's own
M0 investigation already separately measured Kaggle's augmentation and
near-duplicate structure (`docs/methodology.md` §5, L2) — disentangling that
from a subject-leakage claim on a dataset with no subject key at all is a
real, currently open methodological question, not yet a gap this project has
closed.

**Not yet done:** the literature/README.md template asks for this summary
"after ~15–20 papers." Seven papers are verified; roughly 44 more are logged
as candidates but unread. This section should be revisited once at least the
"Key papers" tier from each sub-area guide in the intake file has been
individually verified.


## 2026-11-20 literature pass (prior-work risk for TMLR)

Searched (web, arXiv/PubMed paper index, GitHub, Kaggle) for prior reports that the Kaggle AD corpus is OASIS-1. Findings:
1. The corpus description already gave 200 subjects × 32 slices (2/28/70/100) without naming the source (lincoln2025xdementnet quotes it).
2. One concurrent work (isler2026splitguard) states the Kaggle → 200 OASIS-1 participants correspondence; its repository was unreachable on 2026-11-20 and no manuscript was found.
3. No other paper found that names OASIS-1 as the parent of this 6,400/44,000-image corpus or releases a subject map; peer-reviewed work in Oct 2026 still splits it by image (ramnarain2026cross).
4. The Brain Tumor case study (exp. 009) is preceded by vangala2026scores and uddin2026brain.
Background rows marked "metadata verified" have DOI/title/venue checked against Crossref or arXiv but their full text was not read; cite them only for the general claims stated in the related-work section.

## 2026-11-21 pass: published results on the audited corpus

Searched the PubMed Central / arXiv paper index for studies training on the Kaggle 4-class Alzheimer corpus (6,400 originals) or its 33,984-image augmented release. Each study's evaluation protocol was read in full text. Studies on the different 86k-slice Kaggle OASIS redistribution were excluded (e.g. 10.3390/healthcare11202763, 10.3390/diagnostics15060789, arXiv 2602.00956). So were studies whose corpus could not be identified (10.1038/s41598-025-86635-2, "5,000 images"; 10.3390/jimaging10060141; 10.3389/fonc.2024.1501742). This is a sample, not a systematic review. Paper: Table `tab:literature` (appendix `app:literature`) and the Discussion paragraph "Affected literature".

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

Metadata (authors, venue, volume, article number) were taken from Crossref on 2026-11-21. javid2024early's metadata comes from arXiv.
