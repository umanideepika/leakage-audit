# 005 — Results

Full numeric outputs: `outputs/005-organic-leakage-validation/{metrics,tables,figures}/`.
**Reported separately from `002`/`003`/`004` per §7.4's binding rule —
none of these numbers are pooled with any injected-control result.**
Dataset: 25 labeled OASIS-1 subjects, 21 working-set (168 slices) / 4
`D_ref` (32 slices), the already-committed M4a partition.

## 1. Detector outputs (zero synthetic injection)

| Detector | Detection rate | False positive rate | n undecidable | §7.3 held-out tuning |
|---|---|---|---|---|
| Structural (M2) | **1.00** | **0.00** | 0 | met (threshold-free) |
| Anomaly-threshold (baseline) | **0.00** | 0.15 | 1 | **not met** (hand-set threshold) |

LeakAudit's structural detector correctly flags every literal
record-pooled random split as leaky and every literal subject-grouped
split as clean, on a real, independently-documented leakage mechanism it
was never tuned against. The anomaly-threshold baseline — already known
from the earlier baselines milestone to underperform on OASIS's clinical
features — detects **zero** of the organic leaky trials here; its
threshold, inherited unchanged from a different feature representation, is
simply miscalibrated for pixel-intensity features. See
`figures/detector_comparison.png`.

## 2. Accuracy under the literal Yagis split mechanism

| Regime | Mean accuracy |
|---|---|
| Subject-level split (clean) | 0.5700 |
| Slice-level split (leaky) | 0.6397 |
| **Accuracy inflation (this organic case)** | **+12.2%** |
| Accuracy inflation, OASIS (Yagis et al. 2021, reported) | **+30%** |

Identical numbers to `003-yagis2021-reproduction/`'s accuracy figures —
expected, since both use the same literal `random_split`/`grouped_split`
mechanism over the same data; `003`'s accuracy comparison was already
organic in this sense; `005` additionally supplies the Δ-estimator and
detector evidence needed for §7.4 specifically. See
`figures/accuracy_comparison.png`.

## 3. Δ_inf / Δ_deg / Δ_tot: organic vs. injected

| Source | Synthetic injection | Δ_inf | Δ_deg | Δ_tot |
|---|---|---|---|---|
| **Organic** (`random_split`/`grouped_split`) | **no** | -0.0023 [-0.0853, 0.1420] | 0.0038 [-0.0134, 0.0263] | -0.0062 [-0.0842, 0.1290] |
| Injected reference, severity=1.0 | yes (`construct_arms`, M3) | 0.1582 [0.0546, 0.2678] | -0.0052 [-0.0482, 0.0276] | 0.1634 [0.0688, 0.2595] |

(19/20 seeds succeeded for the organic estimate; seed 13's random split
produced a single-class test fold, where AUROC is undefined — reported,
not hidden.) See `figures/organic_vs_injected_delta.png`.

**The organic Δ_inf is indistinguishable from zero; the injected reference
is not.** This is a real, informative disagreement, not noise to explain
away:

- `construct_arms` at severity 1.0 *guarantees* every eligible
  (multi-slice) subject group is split across train/test, maximizing the
  leakage signal by construction.
- `random_split` gives no such guarantee — at a 20% test fraction on 168
  records, some seeds' random draws leave subject groups more intact than
  others, and the *realized* leakage severity of any single organic split
  is whatever chance produced, not a deliberately maximized worst case.
- The **detector** still correctly calls every one of these organic splits
  leaky (Table 1) — detection is a binary structural question (does *any*
  group cross the boundary?) that doesn't depend on how much damage that
  crossing does. **Quantification is a different, harder question**, and
  this experiment is the first direct, real-data evidence that a
  literal, real leakage mechanism can be reliably *detected* while its
  *quantified effect size*, at natural (non-adversarial) severity, remains
  statistically undecided at this cohort's power. That gap between
  detection and quantification sensitivity was not previously demonstrated
  anywhere in this project on real (non-injected) data.

## 4. Independent corroboration: Young et al. 2025's field-level pattern

Not a reproduction — a second, lower-weight organic touchpoint, since it
requires no new pipeline reproduction and adds a field-level check the
single-pipeline Yagis case cannot provide on its own. Young et al.,
*Diagnostics* 15(18):2348 (2025), scoping-reviewed 44 published
Alzheimer's deep-learning studies (ADNI/AIBL/OASIS/MIRIAD) and found:
confirmed subject-wise splitting (low risk, n=27): 66–90% accuracy (mean
78.5%); slice-wise splitting or other high-risk methodology (n=6): 95–99%
accuracy (mean 97.1%) — an 18.6-point mean gap across a *field* of real
studies, not one pipeline.

This organic case's own gap (0.570 → 0.640, +12.2% relative) is smaller in
absolute terms than Young et al.'s field-level average, and much smaller
than Yagis et al.'s own single-pipeline +30%. All three agree on
**direction** (leaky splitting inflates reported performance) and are
**consistent in ordering** with what a smaller cohort (25 vs. Yagis's 200
subjects; 5 pixel statistics vs. a fine-tuned CNN) predicts. No claim
stronger than directional consistency is made from this second touchpoint
— it was not independently re-run, only cited.

## 5. What claim is now licensed (§7.4, point 2)

Before this experiment, LeakAudit's evidence base licensed only:
*"detects injected leakage of known form at severity ρ\*"* — a statement
about the benchmark, not about practice.

After this experiment, on **exactly one organic case**, LeakAudit is
entitled to a strictly narrower version of the broader claim than "detects
leakage in real studies" in general:

> LeakAudit's structural detector (M2) correctly identifies the real,
> independently-documented subject/slice-level MRI leakage mechanism
> reported by Yagis et al. (2021) on OASIS-1, at its naturally-occurring
> severity, with zero false positives across 20 trials. LeakAudit's
> DiD-based quantification estimator, applied to the same organic
> mechanism without injection, does not resolve a statistically
> distinguishable effect size at this cohort's sample size — detection and
> quantification are shown to have different evidentiary requirements on
> real data, not just in principle.

**§12 still defers how many organic cases are required to license the
unqualified "detects leakage in real studies" claim, and one case does not
settle that open question.** This experiment is the first entry against
that bar, not its resolution — extending it (more organic cases, ideally
outside neuroimaging, and a properly §7.3-compliant threshold-based
detector) remains future work, not something this experiment can claim for
itself.
