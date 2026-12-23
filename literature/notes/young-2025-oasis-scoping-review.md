# Data Leakage in Deep Learning for Alzheimer's Disease Diagnosis: A Scoping Review of Methodological Rigor and Performance Inflation

- **Citation key:** young2025leakage
- **Venue / Year:** Diagnostics 15(18):2348 / 2025
- **Link / DOI:** https://doi.org/10.3390/diagnostics15182348, https://pmc.ncbi.nlm.nih.gov/articles/PMC12468286/

## Problem
Deep-learning models for Alzheimer's diagnosis routinely report >95% accuracy yet fail to translate clinically. Is that gap due to systematic performance inflation from data leakage?

## Approach
Scoping review of 44 studies (from 2,368 records; 90.9% published 2020–2023). Each study is placed in one of three risk tiers: low (confirmed subject-wise splitting), moderate (ambiguous methodology), high (slice-wise splitting, no validation set, or several deficiencies). Reported accuracy is compared across tiers.

## Data & evaluation
Mainly ADNI, AIBL, OASIS and MIRIAD ("68.2% of studies rely on ADNI data", per source). No re-analysis of data: the review classifies published methodology, not raw data or code.

## Findings
- Low risk (n=27): 66–90% accuracy (mean 78.5% ± 7.2%).
- Moderate risk (n=11): 85–96% accuracy (mean 91.3% ± 4.1%).
- High risk (n=6): 95–99% accuracy (mean 97.1% ± 1.8%).
- Only 2 of 44 studies (4.5%) met all three components of what the authors call the "methodological triad."

## Limitations
An audit of published claims, not a re-run of any pipeline, so it cannot produce a corrected Δ_inf-style estimate; it only bins studies by reported methodology. The tier boundaries (66–90 / 85–96 / 95–99) are categorical judgments, not a continuous statistic with an interval.

## Relevance to LeakAudit
The closest existing work to LeakAudit's motivating problem. Per the full text, the review covers ADNI/AIBL/OASIS/MIRIAD and **does not analyze the Kaggle Alzheimer's MRI slice dataset LeakAudit audits.** As distributed, that corpus has no patient or subject identifier (`docs/methodology.md` §5, L3), which explains why no patient-wise re-audit of it exists. LeakAudit later linked the Kaggle images to OASIS-1 subjects by content matching (`docs/decisions/0003-kaggle-corpus-is-linkable-to-oasis1.md`).

The two works differ in kind: Young et al. classify published methodology into risk tiers from paper text; LeakAudit injects leakage of known severity into real pipelines and measures the score gap against a held-out reference set (§6.1–§6.3). The review supplies the field-level evidence that the problem is real and widespread, not a corrected quantitative estimator.

## Quotable lines
- "Studies with confirmed subject-wise data splitting reported accuracies of 66–90%, while those with high data leakage risk claimed 95–99% accuracy." (Abstract, per fetched text)
- "True accuracy ranges from 66–90% when properly validated", described as "comparable to existing clinical methods but far from revolutionary." (per fetched text; no page number in the fetched extract, check against the PDF before quoting)
