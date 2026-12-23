# Scores That Hold, Benchmarks That Leak (Vangala, Guda, Peddi, Vangala)

- **Citation key:** vangala2026scores
- **Link:** arXiv 2610.00421 (v1 2026-09-30)

## Findings (passages read 2026-11-20)
- Table I: Nickparvar corpus, train 5600 / test 1600. Exact (MD5) duplicates 0; near duplicates (NCC ≥ 0.98) **460 (28.75%)**. SARTAJ 65.74% near; Kermany CXR control 0%.
- 432 test images match at ρ ≥ 0.995.
- Patient identity recovered via figshare cjdata.PID (with a warning about column-major arrays).
- Re-evaluation: official vs deduplicated vs external test sets; header-only probe for a source–label confound; 9 architectures × 3 seeds.

## Relevance
Precedes our experiment 009 on the same corpus. Our count of 453/1600 (28.3%, pHash) agrees within 7 images, so 009 serves as an external check of our identity-free detector rather than a new finding.
