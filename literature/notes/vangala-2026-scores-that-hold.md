# Scores That Hold, Benchmarks That Leak (Vangala, Guda, Peddi, Vangala)

- **Citation key:** vangala2026scores
- **Link:** arXiv 2610.00421 (v1 2026-09-30)

## Findings (passages read 2026-11-20)
- Table I: Nickparvar corpus, train 5600 / test 1600: exact (MD5) 0; near (NCC ≥ 0.98) **460 (28.75%)**; SARTAJ 65.74% near; Kermany CXR control 0%.
- 432 test images match at ρ ≥ 0.995.
- Patient identity recovered via figshare cjdata.PID (column-major arrays warning).
- Re-evaluation: official vs deduplicated vs external; header-only probe for source–label confound; 9 architectures × 3 seeds.

## Relevance
Directly precedes our experiment 009 on the same corpus. Our 453/1600 (28.3%, pHash) agrees within 7 images. 009 is now positioned as an external check of our identity-free detector, not a new finding.
