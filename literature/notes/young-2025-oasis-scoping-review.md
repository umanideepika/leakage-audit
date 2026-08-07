# Data Leakage in Deep Learning for Alzheimer's Disease Diagnosis: A Scoping Review of Methodological Rigor and Performance Inflation

- **Citation key:** young2025leakage
- **Venue / Year:** Diagnostics 15(18):2348 / 2025
- **Link / DOI:** https://doi.org/10.3390/diagnostics15182348 — https://pmc.ncbi.nlm.nih.gov/articles/PMC12468286/

## Problem
Do deep-learning models for Alzheimer's disease diagnosis, which routinely report >95% accuracy yet fail to translate clinically, owe that gap to systematic performance inflation from data leakage rather than genuine diagnostic capability?

## Approach
Scoping review of 44 studies (from 2,368 initially identified records; 90.9% published 2020–2023), each risk-stratified into a three-tier framework — low risk (confirmed subject-wise splitting), moderate risk (ambiguous methodology), high risk (slice-wise splitting, absent validation sets, or multiple deficiencies) — and compared for reported accuracy across tiers.

## Data & evaluation
Cohort emphasis is ADNI, AIBL, OASIS, and MIRIAD ("68.2% of studies rely on ADNI data" — per source). No dataset-level re-analysis is performed; the review classifies published studies' *methodology*, not their raw data or code.

## Findings
- Low-risk (n=27): 66–90% accuracy (mean 78.5% ± 7.2%).
- Moderate-risk (n=11): 85–96% accuracy (mean 91.3% ± 4.1%).
- High-risk (n=6): 95–99% accuracy (mean 97.1% ± 1.8%).
- Only 2 of 44 studies (4.5%) satisfied all three components of what the authors call the "methodological triad."

## Limitations
Field-level audit of *published claims*, not an independent re-run of any pipeline on raw data — it cannot itself quantify a Δ_inf-style corrected estimate the way an injection-based protocol can, only bin studies by self-reported methodology. Risk-tier boundaries (66–90 / 85–96 / 95–99) are the authors' own categorical judgment, not a continuous statistic with an interval.

## Relevance to LeakAudit
The closest existing work to LeakAudit's motivating problem, and the most important paper to differentiate against. Per the fetched full text, the review's dataset emphasis is explicitly ADNI/AIBL/OASIS/MIRIAD — **it does not analyze the Kaggle Alzheimer's MRI slice dataset LeakAudit uses.** This independently corroborates the gap LeakAudit's own dataset investigation already found by different means: `docs/methodology.md` §5 (L3) records that the Kaggle corpus has no patient/subject identifier at all, which is *why* no patient-wise re-audit of it exists in this literature — the popular dataset's provenance may not just be under-audited but structurally unauditable at the subject level as distributed. LeakAudit's own decision to restrict real subject-level quantification to OASIS-1 and treat Kaggle only as an L2 (content-duplicate) benchmark is independent, data-derived confirmation of exactly the gap this review's absence implies.

LeakAudit differs from this review in kind, not just in scope: Young et al. classifies published methodology into risk tiers from paper text; LeakAudit injects controlled, known-severity leakage into real pipelines and measures the resulting score gap directly against a held-out reference set (§6.1–§6.3). The two are complementary, not competing — this review supplies the field-level prior that the problem is real and widespread; it does not supply a corrected quantitative estimator.

## Quotable lines
- "Studies with confirmed subject-wise data splitting reported accuracies of 66–90%, while those with high data leakage risk claimed 95–99% accuracy." (Abstract, per fetched text)
- "True accuracy ranges from 66–90% when properly validated—comparable to existing clinical methods but far from revolutionary." (per fetched text; page number not available from the fetched extract — verify against PDF before quoting in the manuscript)
