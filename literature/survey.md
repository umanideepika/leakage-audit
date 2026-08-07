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
