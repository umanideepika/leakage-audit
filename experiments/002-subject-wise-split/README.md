# 002 — Subject-wise split (L3 group leakage)

## Hypothesis

Per the frozen methodology's directional predictions (§10.3): `Δ_inf > SESOI`
for L3 — deliberately allowing a subject's records to cross the train/test
boundary inflates the reported AUROC relative to what the same model
actually achieves on `D_ref`. We expect this inflation to grow with the
injected severity ρ (methodology §6.4's dose-response), and to vanish at
ρ = 0 (§6.4's mandatory self-test).

This could be wrong: on OASIS-1's small labeled, imaging-linked cohort (21
working-set subjects, 4 in `D_ref`), the true effect could be too small to
distinguish from sampling noise at this sample size, in which case the
honest result is `undecided`, not a confirmed null.

## Protocol

- **Dataset:** OASIS-1, restricted to the 25 subjects with both imaging (M1's
  identity registry) and a non-null CDR label (M0's clinical metadata) — see
  `src/leakaudit/experiment/oasis_l3_data.py` for the exact join and its
  sample-size caveats.
- **Task:** binary classification, "any dementia" (CDR > 0) vs. none, from
  `Age`/`eTIV`/`nWBV`/`ASF`, matching the framing validated in M5.
- **Reference set:** the already-committed M4a `D_ref` partition
  (`data/processed/splits/oasis1/d_ref_partition.csv`), restricted to the
  labeled subjects, never reconstructed for this experiment.
- **Leakage type:** L3 (group leakage) — the only type with a dataset able to
  host `D_ref` under this methodology (§6.1, §6.5); L2 is refused with a
  clear error if ever requested here.
- **Severity sweep:** ρ ∈ {0.0, 0.25, 0.5, 0.75, 1.0} (methodology §6.4: "at
  least five levels ... including ρ = 0").
- **Seeds:** 20 per severity (methodology §6.6), paired between the clean and
  leaky arm within each seed.
- **Model:** logistic regression (M5), features standardized on the training
  fold only.
- **Metric:** AUROC (methodology §6.7, primary for binary classification).
- **Uncertainty:** BCa 95% bootstrap intervals; equivalence tested against
  SESOI = 0.01 AUROC (methodology §6.6).
- **Config:** `configs/experiment/002-subject-wise-split.yaml`.

## Controls

Held fixed across severities and seeds: the dataset, the labeled-subject
restriction, the feature set, the model family and its hyperparameters, the
metric, `test_fraction` (0.2), and `D_ref` itself. Only the injected severity
ρ and the trial seed vary. Within a seed, the clean arm is always ρ = 0,
constructed by the same call and seed as the leaky arm — methodology §6.2's
"the split procedure is the single thing that differs."

## Status

complete

## Conclusion

The ρ = 0 self-test passed exactly (every delta = 0.0000, zero-width
interval) — the harness is not confounded. `Δ_inf` rises from ~0.00 at ρ = 0
to ~0.05 by ρ = 0.5 and holds there through ρ = 1.0, a real and plausible
direction (more subject-crossing produces more inflation), but **every 95%
CI at ρ > 0 contains zero, and the equivalence test reports `undecided` at
every non-zero severity** — the working set is too small (21 subjects, ~4 per
test fold) to distinguish this ~0.05 point estimate from noise at the frozen
SESOI. This experiment supports the *direction* of the hypothesis and
demonstrates the full pipeline is not confounded; it does not support a
confirmed, decision-relevant inflation claim at this sample size. See
`RESULTS.md` and `outputs/002-subject-wise-split/`.
