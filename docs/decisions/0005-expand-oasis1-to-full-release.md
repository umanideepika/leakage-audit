# 0005 — Expand OASIS-1 from disc 1 (39 subjects) to the full release (416), and rebuild D_ref

**Date:** 2026-11-15
**Status:** accepted
**Supersedes:** the 39-subject OASIS-1 cohort and its D_ref (methodology §6.1: "partitioned once ... before any experiment")

## What changed

- `data/raw/oasis1/` now holds the full OASIS-1 cross-sectional release: 416 subjects, 436 sessions, 1,688 raw acquisitions. The new dataset digest is `1805103bf2163a12dd0957a29954eafd1b9e018feeedc21f89119d0908358fed`.
- M0 (`build_inventory`), M1 (`build_identity`) and the reference set (`build_reference_set`, seed 0, f = 0.2) were rebuilt in place. The new D_ref has 340 of 1,688 records (20.1%), subject-disjoint, and all validation checks pass. Restricted to labelled subjects for the experiments: working set 188 subjects, D_ref 47 subjects. Before: 21 and 4.
- Experiments 002–005 were re-run unchanged on the new cohort.

## Why this does not violate "D_ref is constructed once"

The rule exists so that a reference set cannot be re-drawn after looking at results. That isn't what happened here. The cohort itself changed, from a 9% subset to the complete public release, and the old D_ref (8 subjects, 4 labelled) cannot host the larger cohort's experiments. The new D_ref was drawn once, with the same seed and procedure, *before* any experiment was run on the full cohort, and it is committed (`data/processed/splits/oasis1/d_ref_partition.csv`).

**The disc-1 state remains fully reproducible.** The previous partition, outputs and tables are in git at commit `d5a834c` (`git show d5a834c:data/processed/splits/oasis1/d_ref_partition.csv`, and likewise for `outputs/`).

## What the re-run showed (full cohort, 20 seeds, SESOI 0.01 AUROC)

| Experiment | Disc-1 (old) | Full cohort (new) |
|---|---|---|
| 002, LR, clinical features | Δ_inf undecided at every severity (attributed to small n) | Δ_inf ≈ 0 (−0.009 to +0.007), still undecided: CIs ±0.03–0.05. Subject-level CIs similar |
| 003, Yagis slice split, LR, pixel stats | small inflation | accuracy +5.5% (0.585 → 0.617); Δ_inf detectably nonzero at ρ = 0.75 (0.040 [0.008, 0.069]) |
| 004, LR / linear SVM | LR undecided; SVM sign-unstable | both ≈ 0, undecided; **the SVM sign instability is gone** |
| 004, random forest | ceiling effect (T_leak = 1) | **Δ_inf 0.21–0.26, detectably nonzero at every ρ > 0** |
| 005, organic Yagis case | detection 1.00 / 0.00; Δ_inf undecided | detection 1.00 / 0.00; Δ_inf 0.020 [−0.012, 0.051], undecided |

## Consequences for claims

- The draft blamed the null results on cohort size. With roughly 9× the subjects, LR on subject-level clinical features still shows no detectable inflation. The better reading is about **capacity**: leakage inflates estimates for a model that can memorise subjects (RF: Δ_inf ≈ 0.25) and barely moves a linear model. The CNN probe (experiment 007) tests this in the setting of the audited literature.
- The draft's "SVM sign instability" and "RF ceiling effect" were small-sample artifacts and must be dropped or reframed.
- 002 now also reports subject-level (group) bootstrap intervals (`group_delta_*` columns in `outputs/002-subject-wise-split/metrics/quantification.csv`).
