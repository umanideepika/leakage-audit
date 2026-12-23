# 0002: Center the protocol on auditing real benchmarks

**Date:** 2026-08-06
**Status:** accepted

## What changed

This changes emphasis only. No definition, formula, scope decision or rule in
`docs/methodology.md` is altered: §11's decision list, §3's scope, the six types
in §5, §6's estimator and §7's detector protocol are unchanged. What changes is
which parts of the protocol are presented as the primary contribution and which
as supporting validation, in four places:

1. **§1 (Purpose).** The closing sentence said "Question 2 [Quantification] is
   the empirical core. Question 3 [Detection] is the contribution that makes the
   work useful to practitioners." This is inverted. For a project whose object is
   auditing real, published benchmarks, Detection, and specifically §7.4's
   organic validation against a benchmark family's own documented leakage, is the
   empirical core. Quantification is kept as the calibration that makes an
   organic finding interpretable, not as a competing main result.
2. **§5 (Taxonomy), opening.** One sentence added: L2 and L3 are the applied
   focus for a single-benchmark-family audit, while L1, L5 and L6 remain part of
   the taxonomy's completeness claim. No type is removed, redefined or moved out
   of scope; the sentence makes explicit what §5 already implied.
3. **§7.4 (Organic leakage validation), opening.** One sentence added naming this
   section as the central validation for any claim about real benchmarks, instead
   of leaving its importance to be inferred from its position as the last
   subsection of §7.
4. **§6.5 (Design).** Kaggle's role (no patient key, so no reference set, so no
   quantification) is restated: the missing key is itself an audit finding about
   the benchmark family's auditability, not only a constraint on the design.

## Why

A review of whether the protocol fits the project's scope, auditing patient-level
data leakage in public Alzheimer's MRI benchmarks, found that its substance fits
(identity reconstruction, the structural detector and §7.4's organic validation
are on topic) but its stated emphasis did not. §1 framed controlled
quantification as the core and detection as secondary. That centered the work on
a synthetic severity-injection result from one small cohort instead of on real
leakage found in real benchmarks, which is the actual subject.

## What did not change

No module, dataset or experiment was added or proposed. The injection and
quantification machinery (§6) is kept in full and still reported. It is the only
way to show that a detector has known sensitivity and specificity (§7.2's
positive and negative controls) and to calibrate how a measured severity maps to
an effect size. Without it, the organic finding in §7.4 would have no validated
instrument. Only its role changed: supporting evidence for the detector, not the
main claim.

## Consequences

- `docs/methodology.md` §1, §5, §6.5 and §7.4 get narrow wording changes.
- Result write-ups follow the same emphasis: they lead with real-benchmark
  auditing and organic validation, and the Kaggle-has-no-patient-ID finding and
  the organic-validation result are stated more directly, with no new content.
- No experiment output, config, table or figure changes.
