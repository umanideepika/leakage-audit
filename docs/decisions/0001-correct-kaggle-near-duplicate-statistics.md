# 0001: Correct the Kaggle near-duplicate statistics in methodology §5

**Date:** 2026-08-06
**Status:** accepted

## What changed

`docs/methodology.md` §5 (L2) is corrected from:

> "462 redundant files by exact hash, and 1,375 near-duplicate clusters
> covering 4,058 images (9.22%)"

to:

> "462 redundant files by exact hash, and 1,386 near-duplicate clusters
> covering 3,549 images (8.07%)"

The Kaggle "Known issues" field in `data/MANIFEST.md` stated the same
"1,375 clusters covering 4,058 images (9.22%)" and also claimed the figure had
been "verified live" by the inventory validation. It is corrected to the
same numbers, and the claim is removed as false (see Evidence). Two source
comments that repeated the stale figure
(`src/leakaudit/baselines/exact_duplicate_only.py`,
`src/leakaudit/baselines/run_baseline_comparison.py`) are also corrected. These
are comments only and did not affect any computed result.

The exact-duplicate figures (462 redundant files, 195 clusters, 657 records) are
unchanged. Only the near-duplicate figures were wrong.

## Evidence

Each claim below cites a git command, file or timestamp. Where the evidence
stops, this is stated.

1. **The near-duplicate clustering code has never changed.**
   `git log --oneline -- src/leakaudit/data/` shows one commit, `795df8e`
   (the inventory-building commit), which is also the only commit touching
   `docs/methodology.md`. The "1,375/4,058/9.22%" text and the clustering code
   that produces the real number were committed together.

2. **The clustering is deterministic.**
   `src/leakaudit/data/duplicates.py::_cluster_by_column` groups rows by exact
   equality on the `dhash256` column via `pandas.groupby` and assigns cluster IDs
   from `sorted(dup_hashes)`. There is no random seed, no iteration-order
   dependency and, per the module docstring, no fuzzy or threshold-based matching
   ("Fuzzy/threshold-based near-duplicate clustering is explicitly deferred in
   `docs/methodology.md` §12 and is not implemented here"). The same input rows
   always give the same output.

3. **The raw Kaggle file set is byte-identical at both measurement points.**
   `data/MANIFEST.md` (committed later, `5382997`) records the Kaggle dataset
   digest as
   `0ea29717e256ba5ec336d69724dd3986c1c8e102e00968559b9855697e35247b`, a hash
   over (relative path, sha256) of every raw file, computed by
   `leakaudit.data.hashing.dataset_digest`. The digest column in the current
   `data/processed/kaggle_alzheimer_4class/inventory.csv` is identical, so the
   raw files and their content have not changed since that commit.

4. **Three real-data snapshots across the project's history agree with each
   other and with today's measurement, and none agrees with the stated figure:**

   | Artifact | Filesystem mtime | Near-dup clusters | Records |
   |---|---|---|---|
   | `identity_registry.csv` (identity registry) | 2026-08-05 18:49:08, 12 minutes after commit `795df8e` (18:37:44) | 1,386 | 3,549 |
   | `injection_dose_response_l2_trials.csv` (real-data dose-response validation; `n_violated_groups` at severity=1.0, achieved_severity=1.0, so `n_violated_groups == n_eligible_groups`) | 2026-08-05 19:58:00 | 1,386 | n/a |
   | `duplicate_clusters.csv` + `inventory.csv` (latest full regeneration) | 2026-08-05 23:42:25 | 1,386 | 3,549 |

   `identity_registry.csv` was written 12 minutes after the commit that
   introduced the "1,375/4,058" text. It is the earliest recoverable snapshot of
   the dataset's structure, and it already shows 1,386/3,549. No artifact in the
   repository, at any point, records a run that produced 1,375 clusters or 4,058
   images.

5. **The "verified live" claim in `data/MANIFEST.md` is contradicted by (4).**
   That entry (committed `5382997`, 2026-08-05 23:45:44, three minutes after the
   23:42:25 regeneration) says the 1,375/4,058/9.22% figure was "verified live".
   A live check at 23:45:44 would have read the just-regenerated files, which
   already showed 1,386/3,549. The most consistent explanation is that the text
   was copied from `docs/methodology.md` §5 without checking it against the
   processed data. No artifact proves this, so it is reported as the explanation
   the evidence supports, not a certainty.

## What could not be determined

**The origin of "1,375" and "4,058" cannot be established from the repository.**
Commit `795df8e` is a single squashed commit with no finer history, and no
script output, log or test fixture records a run producing those numbers. Two
explanations fit, and neither can be proven:

- §5 described a richer method than was implemented: "obtained with a 256-bit
  perceptual hash whose every cluster was then **confirmed pixel-wise**". No
  pixel-wise confirmation step exists in `duplicates.py` or any other committed
  code. An uncommitted one-off script could in principle have pruned some
  clusters before the number was written down, but there is no evidence that
  such a script existed.
- The number was a manual estimate or transcription error made while drafting
  §5, never produced by the pipeline.

This record corrects the documented figures to what the implemented,
deterministic pipeline consistently produces, without asserting a cause for the
original error.

## Is the implementation or the methodology correct?

**The implementation matches the methodology's own decisions.** `duplicates.py`
implements what §11/§12 fixed: exact-hash tiers only, with fuzzy near-duplicate
matching left in §12's deferred list ("The near-duplicate similarity threshold
per data modality (L2)", still undecided). **The numeric claim in §5's prose was
wrong**, and that is what this record corrects.

## Are any experiment results affected?

**No.** Every experiment that uses Kaggle's duplicate structure
(`outputs/baseline-comparison/`, both `baseline_comparison.csv` and
`kaggle_l2_severity_sweep.csv`; the structural detector validation,
`structural_audit_l2_trials.csv`; and the dose-response validation,
`injection_dose_response_l2_trials.csv`) reads directly from
`inventory.csv`/`identity_registry.csv`, never from the prose in
`docs/methodology.md`. The table above shows the live data has been
1,386/3,549 since 12 minutes after the dataset was first built, before any
experiment ran. Every detection rate, false-positive rate and severity-sweep
result was computed on the correct structure. Only the prose description was
wrong.

## Consequences

- `docs/methodology.md` §5 corrected to 1,386 clusters / 3,549 images (8.07%).
  No other claim in §5 changes.
- `data/MANIFEST.md`'s Kaggle entry corrected to match, with the false
  "verified live" claim removed.
- Two stale source comments corrected (no logic change).
- No experiment output, config or result changes.
