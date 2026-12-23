# 005: Results

Cohort: full OASIS-1 release (188 working-set, 47 reference-set labelled subjects).

**Commit:** `691fb752b0af2717db615b0754ee2ea6fc487acd`
**Config:** `configs/experiment/005-organic-leakage-validation.yaml`
**Full numeric outputs:** `outputs/005-organic-leakage-validation/{metrics,tables,figures}/`

Reported separately from 002/003/004, as the methodology requires; none of
these numbers are pooled with an injected-control result. Dataset: the
slice-level OASIS-1 dataset from 003 (8 slices per subject), split by the
committed `D_ref` partition.

## 1. Detector outputs (no synthetic injection)

| Detector | Detection rate | False positive rate | n undecidable | Held-out tuning |
|---|---|---|---|---|
| Structural | **1.00** | **0.00** | 0 | met (threshold-free) |
| Anomaly-threshold (baseline) | **0.00** | 0.00 | 0 | **not met** (hand-set threshold) |

Over 20 seeds, the structural detector flags every record-pooled random
split as leaky and every subject-grouped split as clean, on a real,
independently documented leakage mechanism it was never tuned on. The
anomaly-threshold baseline flags nothing: it detects none of the organic
leaky splits and raises no false positives. Its threshold, carried over
unchanged from a different feature representation, is never exceeded on
pixel-intensity features. See `figures/detector_comparison.png`.

## 2. Accuracy under the Yagis split mechanism

| Regime | Mean accuracy (20 seeds) |
|---|---|
| Subject-level split (clean) | 0.5850 |
| Slice-level split (leaky) | 0.6169 |
| **Accuracy inflation (this organic case)** | **+5.5%** |
| Accuracy inflation, OASIS (Yagis et al. 2021, reported) | **+30%** |

These match the accuracy figures in `003-yagis2021-reproduction/`, as
expected, since both use the same `random_split`/`grouped_split` mechanism
on the same data. The 003 accuracy comparison was already organic in this
sense; 005 adds the Δ-estimator and detector evidence the organic stage
asks for. See `figures/accuracy_comparison.png`.

## 3. Δ_inf / Δ_deg / Δ_tot: organic vs. injected

| Source | Synthetic injection | Δ_inf (95% CI) | Δ_deg (95% CI) | Δ_tot (95% CI) |
|---|---|---|---|---|
| **Organic** (`random_split`/`grouped_split`) | **no** | 0.0195 [-0.0124, 0.0509] | 0.0031 [-0.0042, 0.0092] | 0.0164 [-0.0155, 0.0460] |
| Injected reference, severity=1.0 | yes (`construct_arms`) | 0.0305 [0.0005, 0.0626] | 0.0003 [-0.0081, 0.0094] | 0.0303 [-0.0005, 0.0594] |

Seed-level BCa intervals over 20 seeds. For the organic estimate, the
subject-level interval (235 subjects, 2,000 resamples) is
[-0.0193, 0.0609] for Δ_inf, [-0.0048, 0.0107] for Δ_deg and
[-0.0211, 0.0569] for Δ_tot.

| Source | Equivalence Δ_inf | Equivalence Δ_deg | Equivalence Δ_tot |
|---|---|---|---|
| Organic | undecided | equivalent_to_zero | undecided |
| Injected reference, severity=1.0 | undecided | equivalent_to_zero | undecided |

SESOI = 0.01 AUROC; equivalence uses the 90% interval against ±SESOI (see
`docs/methodology.md`). The injected reference is the ρ = 1.0 cell of
`003-yagis2021-reproduction/`. See `figures/organic_vs_injected_delta.png`.

**The organic Δ_inf is positive but undecided.** Its point estimate (0.0195)
is below the injected reference (0.0305), and both its seed-level and
subject-level 95% CIs contain zero. The injected reference's seed-level CI
just excludes zero, but its equivalence outcome is also `undecided`.

- `construct_arms` at severity 1.0 *guarantees* every eligible (multi-slice)
  subject group is split across train/test, which maximizes the leakage by
  construction.
- `random_split` gives no such guarantee. Some seeds leave subject groups
  more intact than others, so the realized severity of an organic split is
  whatever chance produced, not a worst case.
- The **detector** still calls every organic split leaky (section 1).
  Detection is a binary structural question (does *any* group cross the
  boundary?) and does not depend on how much the crossing changes the
  score. **Quantification is a harder question.** On this case a real
  leakage mechanism is reliably *detected* while its *effect size* for a
  linear model on pixel statistics stays undecided.

## 4. Independent corroboration: Young et al. 2025

Not a reproduction. It is a second, lower-weight organic reference that adds
a field-level check the single-pipeline Yagis case cannot provide. Young et
al., *Diagnostics* 15(18):2348 (2025), reviewed 44 published Alzheimer's
deep-learning studies (ADNI/AIBL/OASIS/MIRIAD). Confirmed subject-wise
splitting (low risk, n=27): 66–90% accuracy (mean 78.5%). Slice-wise
splitting or other high-risk methodology (n=6): 95–99% accuracy (mean
97.1%). That is an 18.6-point mean gap across a field of real studies.

The gap in this organic case (0.5850 → 0.6169, +5.5% relative) is much
smaller than Young et al.'s field average and Yagis et al.'s +30%. All three
agree on **direction** (leaky splitting inflates reported performance). The
cohort here (235 labelled subjects) is comparable to Yagis et al.'s 200, so
the smaller magnitude is attributed to the classifier (5 pixel statistics
and logistic regression vs. a fine-tuned CNN). Only directional consistency
is claimed from this reference; it was cited, not re-run.

## 5. What claim this supports

Before this experiment, the evidence supported only: *"detects injected
leakage of known form at severity ρ\*"*, a statement about the benchmark,
not about practice.

After it, on **one organic case**, LeakAudit supports a narrower claim than
"detects leakage in real studies":

> LeakAudit's structural detector correctly identifies the real,
> independently documented subject/slice-level MRI leakage mechanism
> reported by Yagis et al. (2021) on OASIS-1, at its naturally occurring
> severity, with zero false positives across 20 trials. LeakAudit's
> DiD-based quantification estimator, applied to the same organic mechanism
> without injection and with a linear model on pixel statistics, gives a
> positive but undecided effect size (Δ_inf = 0.0195 [-0.0124, 0.0509]).
> Detection and quantification have different evidentiary requirements on
> real data.

The methodology leaves open how many organic cases are needed for the
unqualified "detects leakage in real studies" claim, and one case does not
settle it. Further work would add more organic cases, ideally outside
neuroimaging, and a threshold-based detector calibrated on held-out data.
