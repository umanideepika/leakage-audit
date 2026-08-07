# 0001 — Correct Kaggle near-duplicate statistics in methodology §5

**Date:** 2026-08-06
**Status:** accepted

## What changed

`docs/methodology.md` §5 (L2) is corrected from:

> "462 redundant files by exact hash, and 1,375 near-duplicate clusters
> covering 4,058 images (9.22%)"

to:

> "462 redundant files by exact hash, and 1,386 near-duplicate clusters
> covering 3,549 images (8.07%)"

`data/MANIFEST.md`'s Kaggle "Known issues" field, which stated the same
"1,375 clusters covering 4,058 images (9.22%)" figure and additionally
claimed it was "verified live by M0's validation, not merely asserted,"
is corrected to the same numbers, and that claim is removed as false (see
Evidence, below). Two source-comment references
(`src/leakaudit/baselines/exact_duplicate_only.py`,
`src/leakaudit/baselines/run_baseline_comparison.py`) that had propagated
the stale figure are also corrected; these are prose comments only and did
not affect any computed result (see "Are results affected," below).

Exact-duplicate figures (462 redundant files, 195 clusters, 657 records)
are unchanged — only the near-duplicate figures were wrong.

## Why (evidence, not speculation)

**Investigation constraint respected:** every claim below is backed by a
specific git command, file, or timestamp cited inline. Where the evidence
runs out, that is stated explicitly rather than filled in with a guess.

1. **The near-duplicate clustering code has never changed.**
   `git log --oneline -- src/leakaudit/data/` shows exactly one commit,
   `795df8e` ("Implement M0..."), which is also the only commit touching
   `docs/methodology.md`. `docs/methodology.md`'s "1,375/4,058/9.22%" text
   and the near-duplicate clustering code that produces the real number
   were authored and committed together, in the same commit.

2. **The clustering algorithm is deterministic by construction.**
   `src/leakaudit/data/duplicates.py::_cluster_by_column` groups rows by
   *exact* equality on the `dhash256` column via `pandas.groupby`, assigns
   cluster IDs from `sorted(dup_hashes)`. There is no random seed, no
   iteration-order dependency, and — per the module's own docstring —
   no fuzzy/threshold-based matching at all ("Fuzzy/threshold-based
   near-duplicate clustering is explicitly deferred in
   `docs/methodology.md` §12 and is not implemented here"). Given the same
   input rows, this code cannot produce two different outputs.

3. **The raw Kaggle file set is proven byte-identical between the two
   measurement points.** `data/MANIFEST.md` (committed later, `5382997`)
   records the Kaggle dataset digest as
   `0ea29717e256ba5ec336d69724dd3986c1c8e102e00968559b9855697e35247b` — a
   pure hash of every raw file's own sha256, computed by
   `leakaudit.data.hashing.dataset_digest`. The digest column in the
   *current* `data/processed/kaggle_alzheimer_4class/inventory.csv` is
   identical. Since this digest is a hash over (relative path, sha256) for
   every raw file, an identical digest proves the raw file set — same
   files, same content — has not changed since that commit.

4. **Three independent real-data snapshots, spanning the full project
   history, all agree with each other and with today's measurement — and
   none agrees with methodology's stated figure:**

   | Artifact | Filesystem mtime | Near-dup clusters | Records |
   |---|---|---|---|
   | `identity_registry.csv` (M1) | 2026-08-05 18:49:08 — 12 minutes after commit `795df8e` (18:37:44) | 1,386 | 3,549 |
   | `injection_dose_response_l2_trials.csv` (M3's real-data validation; `n_violated_groups` at severity=1.0, achieved_severity=1.0, so `n_violated_groups == n_eligible_groups`) | 2026-08-05 19:58:00 | 1,386 | — |
   | `duplicate_clusters.csv` + `inventory.csv` (latest full regeneration) | 2026-08-05 23:42:25 | 1,386 | 3,549 |

   `identity_registry.csv`'s mtime is 12 minutes after the commit that
   introduced the "1,375/4,058" text — the earliest recoverable snapshot
   of this dataset's structure in the repository — and it already shows
   1,386/3,549, not 1,375/4,058. No artifact anywhere in this repository,
   at any point in its history, records a run that produced 1,375 clusters
   or 4,058 images.

5. **`data/MANIFEST.md`'s "verified live" claim is contradicted by (4).**
   That entry (committed `5382997`, 2026-08-05 23:45:44 — three minutes
   after the 23:42:25 regeneration in the table above) states the
   1,375/4,058/9.22% figure was "verified live by M0's validation, not
   merely asserted." A genuine live check at 23:45:44 would necessarily
   have read the just-regenerated `inventory.csv`/`duplicate_clusters.csv`
   from 23:42:25, which already showed 1,386/3,549. The stated figure
   could not have been produced by an actual check at that time. The most
   consistent explanation the evidence supports is that this text was
   copied from `docs/methodology.md` §5 without independently checking it
   against the real, already-regenerated processed data — but no artifact
   proves this was the mechanism, so it is reported as the evidence-
   consistent explanation, not a certainty.

## What could not be determined (stated explicitly, not guessed)

**The origin of the specific figures "1,375" and "4,058" cannot be proven
from this repository.** Commit `795df8e` is a single, atomic, already-
squashed commit with no finer-grained history inside it, and no artifact
anywhere in the repository — no script output, no log, no test fixture —
ever records a run producing those numbers. Two possibilities are
consistent with the available text but neither is provable:

- `docs/methodology.md` §5's own prose describes a method richer than what
  was implemented: "obtained with a 256-bit perceptual hash whose every
  cluster was then **confirmed pixel-wise**." No pixel-wise confirmation
  or pruning step exists anywhere in `duplicates.py` or any other
  committed code. If such a step was ever run (e.g. as a one-off,
  uncommitted exploratory script) it could in principle have pruned some
  hash-based clusters before the number was written down — but there is
  no evidence such a script ever existed, ran, or produced these exact
  numbers.
- The number may simply have been a manual estimate or transcription error
  made while drafting §5, never actually generated by any run of the
  pipeline.

Both remain unproven. This decision record corrects the documented
figures to what the implemented, deterministic, evidence-corroborated
pipeline actually and consistently produces, without asserting a specific
cause for the original error.

## Is the implementation or the methodology correct?

**The implementation is correct relative to the methodology's own binding
decisions.** `duplicates.py`'s docstring implements exactly what §11/§12
committed to: exact-hash tiers only, with fuzzy/threshold-based near-
duplicate matching explicitly left in §12's "Deferred" list ("The near-
duplicate similarity threshold per data modality (L2)" — still undecided).
**The specific numeric claim in §5's prose was incorrect** and is what
this record corrects.

## Are any published experiment results affected?

**No.** Every experiment that uses Kaggle's duplicate structure —
`outputs/baseline-comparison/` (both `baseline_comparison.csv` and
`kaggle_l2_severity_sweep.csv`), M2's structural detector validation
(`structural_audit_l2_trials.csv`), and M3's dose-response validation
(`injection_dose_response_l2_trials.csv`) — reads directly from
`inventory.csv`/`identity_registry.csv`, never from the prose figure in
`docs/methodology.md`. Table 3.2's evidence above shows that live data has
been 1,386/3,549 since 12 minutes after the dataset was first built, which
is before any of M1–M6's experiments ever ran. Every reported detection
rate, false-positive rate, and severity-sweep result in this repository
was computed against the correct real structure throughout. Only the
*prose description* of that structure was wrong.

## Consequences

- `docs/methodology.md` §5 corrected to 1,386 clusters / 3,549 images
  (8.07%) — a narrow, numeric-only edit; no other claim in §5 changes.
- `data/MANIFEST.md`'s Kaggle entry corrected to match, with the false
  "verified live" claim removed.
- Two stale source-comment references corrected (no logic change).
- No experiment output, config, or committed result changes.
