# 0002 — Reframe the protocol's stated emphasis around real-benchmark auditing

**Date:** 2026-08-06
**Status:** accepted

## What changed

This is a **framing-only** change: no definition, formula, scope decision, or binding
rule in `docs/methodology.md` is altered. §11's decision list is unchanged; §3's scope
is unchanged; the taxonomy in §5 still defines all six types; §6's estimator and §7's
detector protocol are untouched. What changes is which parts of the already-frozen
protocol are presented as this document's *primary* empirical contribution versus
*supporting* validation, in four places:

1. **§1 (Purpose):** the closing framing sentence previously read "Question 2
   [Quantification] is the empirical core. Question 3 [Detection] is the contribution
   that makes the work useful to practitioners." This is inverted: for a paper whose
   object is auditing real, published benchmarks, Detection — specifically, §7.4's
   organic validation against a benchmark family's own real, documented leakage — is
   the empirical core, and Quantification is retained as the calibration that makes a
   detector's organic finding interpretable, not as a competing headline result.
2. **§5 (Taxonomy), opening:** one clarifying sentence added stating that L2 and L3 are
   this protocol's applied focus for a single-benchmark-family audit, while L1/L5/L6
   remain part of the taxonomy's completeness claim rather than the object of the audit.
   No type is removed, redefined, or reclassified as out of scope; this restates §5's
   own already-existing "five tested" / implementation-scope facts (already documented
   precisely in `paper/sections/02-methodology.tex` and `03-experimental-setup.tex`)
   as an explicit emphasis rather than leaving a reader to infer it.
3. **§7.4 (Organic leakage validation), opening:** one sentence added identifying this
   section as the protocol's central empirical validation for a paper making a
   real-benchmark claim, rather than leaving its relative importance to be inferred
   from its position as the last subsection of §7.
4. **§6.5 (Design):** Kaggle's role — no patient key, hence no reference set, hence no
   quantification — is reframed from a scoping footnote to an explicit statement that
   this absence is itself a first-class audit finding about that benchmark family's
   auditability, not merely a constraint on this protocol's own design.

## Why

A critical review of whether the current protocol, as emphasized, suits a paper titled
"Auditing Patient-Level Data Leakage in Public Alzheimer's MRI Benchmarks" found that
the protocol's *substance* is well-suited (identity reconstruction, the structural
detector, and §7.4's organic-validation stage are directly on-topic) but its *stated
emphasis* is not: as written, §1 frames controlled quantification as the empirical
core and detection as secondary, which centers the protocol on a synthetic
severity-injection result measured on one small cohort rather than on real, discovered
leakage in real benchmarks — the paper's actual subject.

## What did not change, and why

No new module, dataset, or experiment was added or is proposed here.
The injection and quantification machinery (§6) is retained in full and still reported
in `paper/sections/04-results.tex`: it remains the protocol's only mechanism for
proving a detector has known sensitivity and specificity (§7.2's positive/negative
controls) and for calibrating how a measured severity translates to an effect size, and
removing it would leave the organic finding in §7.4 without validated instrumentation.
Only its narrative role — supporting evidence for the detector, not the paper's
headline claim — changed.

## Consequences

- `docs/methodology.md` §1, §5, §6.5, and §7.4 gain narrow, framing-only prose edits.
- `paper/sections/02-methodology.tex` and `04-results.tex` are updated to match this
  emphasis: the opening framing of each foregrounds real-benchmark auditing and organic
  validation, and existing prose describing the Kaggle-has-no-patient-ID finding and
  the organic-validation result is strengthened without adding new content.
- No experiment output, config, table, or figure changes as a result of this record.
