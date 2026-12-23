# Methodology: the LeakAudit protocol

Changes to this document require a dated record in `docs/decisions/` stating what
changed and why. Several later findings are recorded there rather than rewritten
here; where a section below has been superseded, it says so and points to the record.

This document fixes what LeakAudit tests and how. It applies to `src/leakaudit/` and
to every experiment in `experiments/`. It contains no implementation.

---

## 1. Purpose

LeakAudit answers three questions, in order:

1. **Definition.** Which pipeline construction errors count as data leakage, stated
   precisely enough to classify a given pipeline as leaky or clean?
2. **Quantification.** For each leakage type, how much does it inflate the reported
   performance, and does it also make the model worse?
3. **Detection.** Can leakage be detected automatically from a pipeline and its
   artifacts, without a clean counterfactual, and at what sensitivity?

Detection is the main empirical contribution: auditing real, published benchmarks for
the leakage they contain (§7.4). This is what a practitioner reusing a public benchmark
needs to know. Quantification supports it. A detector is credible only after §7.2's
controlled injection shows that it catches leakage of known severity and stays silent
on clean data, and the resulting effect sizes give the calibration needed to interpret
an organic finding. When the protocol is applied to one benchmark family, §7.4's
organic validation against that family's own documented leakage is the main result;
§6's injected quantification is supporting evidence that the detector and estimator
behave correctly (`docs/decisions/0002`).

---

## 2. Operational definition

> **Leakage** occurs when information that would be unavailable at deployment time
> influences either the fitting of a model or the selection among models, such that
> the study's reported performance estimate is no longer a valid estimate of
> deployment performance.

The protocol relies on three consequences of this definition:

- **Leakage is a property of a pipeline, not of a dataset.** The same table can be
  used leakily or cleanly, so an audit takes a pipeline plus its data as input, never a
  dataset alone.
- **The harm is to the estimate first.** Leakage corrupts the reported number whenever
  the leaked information is predictive on the evaluation distribution. That condition
  can fail; stating it as a condition rather than as part of the definition keeps the
  directional predictions in §10 falsifiable. Whether leakage also degrades the fitted
  model is a separate, measurable question. §6 keeps the two apart, because conflating
  them is the most common error in the existing literature.
- **"Unavailable at deployment" requires a stated deployment scenario.** A feature is
  not leaky in the abstract. Every audited pipeline must declare its inference-time
  information set; without one, leakage is undecidable. The declaration is a required
  field of the audit input (§8).

---

## 3. Scope

**In scope.** Supervised learning on grouped or repeated-measures data, concretely
structural MRI with subject-level grouping, where the analyst controls the full
pipeline from raw records to reported metric. Time-indexed data was in scope until the
benchmark was inspected (see the temporal-leakage row below).

**Out of scope:**

| Excluded | Reason |
|---|---|
| Benchmark contamination of pretrained foundation models | The training corpus is unobservable, so the clean arm of §6 cannot be built. Different problem, different method. |
| Adversarial or intentional result manipulation | LeakAudit assumes good-faith pipelines that contain mistakes. Detectors tuned against an adversary are a different threat model. |
| Distribution shift between study and deployment | Excluded as an object of study, because it is not an information-availability violation: the pipeline is correct and the world changed. It still appears in the protocol. §6.1's reference set is shifted relative to the working set by construction, so shift enters every measurement as a nuisance term, and §6.3's estimator cancels it. |
| Label noise and annotation error | Corrupts the target, not the train/test information boundary. |
| Temporal leakage (L4) | Removed on verified evidence: neither benchmark dataset has a temporal key. The Kaggle corpus has no EXIF block and no metadata file. OASIS-1 exposes no acquisition date in its spreadsheet or per-subject records, and its `Delay` field covers only the 20 repeat-session subjects, none of which have imaging in the present subset. Without a temporal key there is no correct chronological split, so neither arm of §6.2 can be built. |

Excluding foundation-model contamination is the most consequential scoping decision.
It keeps the audit falsifiable: every claim can be checked against a pipeline whose
clean version can be built and run.

---

## 4. Where leakage enters

```mermaid
flowchart TD
    A[Raw records] --> B[Record resolution<br/>dedup, entity linkage]
    B --> C[Feature construction]
    C --> D{Split}
    D -->|train| E[Fit transforms]
    D -->|test| F[Held-out records]
    E --> G[Fit model]
    G --> H[Model selection<br/>tuning, early stopping]
    H --> I[Report metric]
    F --> I

    B -. "L2 duplicates survive" .-> D
    C -. "L5 illegitimate features" .-> C
    D -. "L3 group split" .-> D
    C -. "L1 fit scope crosses the split" .-> E
    F -. "L6 test set informs selection" .-> H
```

Every leakage type in §5 is an edge that crosses the `Split` boundary in the wrong
direction. This shared mechanism is why the taxonomy is closed rather than an
open-ended list of anecdotes.

---

## 5. Taxonomy

Six types are defined and five are tested. L4 stays in the taxonomy for completeness
but is out of scope (§3), because the benchmark cannot instrument it. For an audit of
patient-level leakage in one benchmark family, **L2 (duplicate contamination) and L3
(group/patient leakage) are the applied focus**: they are the two types with direct
real-world instances in that family. L1, L5 and L6 remain part of the taxonomy's
completeness claim, not the object of the audit (`docs/decisions/0002`).

Each tested type has a **severity parameter**, a continuous or ordinal knob that
controls how much leakage is injected, because a detector that only works on fully
corrupted pipelines is useless in practice. Dose-response is mandatory (§6.4).

The experiment IDs below are the original plan. The experiments that were actually
run use different numbers; see `experiments/README.md`.

| ID | Type | Mechanism | Severity parameter | Planned experiment |
|---|---|---|---|---|
| **L1** | Fit-scope violation | Transform statistics estimated on data spanning the split | Fraction of test rows included in the fit | `003-preprocessing-before-split` |
| **L2** | Duplicate contamination | Identical or near-identical records land in both train and test | Fraction of test rows with a train duplicate; similarity threshold | `004-duplicate-contamination` |
| **L3** | Group leakage | Records sharing an entity (subject, site, session) cross the split | Fraction of groups spanning folds | `002-subject-wise-split` |
| **L4** | Temporal leakage | Training data postdates test data, or features encode the future | *(no temporal key available)* | *out of scope (§3)* |
| **L5** | Illegitimate features | A feature is a proxy for, or a consequence of, the target | Predictive strength of the injected proxy | `006-target-leakage-features` |
| **L6** | Selection leakage | The test set influences tuning, early stopping, or model choice | Number of evaluations against the test set | `007-test-set-reuse` |

`001-baseline-random-split` is the clean control for the five tested types.

### L1: fit-scope violation

Split into two sub-cases, because they behave differently and prior work often merges
them:

- **L1a, label-independent:** scaling, imputation, PCA, vocabulary construction and
  embedding fitting estimated over train+test features. No test labels are used.
  Effects are usually small but nonzero, and grow as *n* shrinks.
- **L1b, label-dependent:** feature selection, target/impact encoding and class
  rebalancing (e.g. synthetic oversampling) computed with test labels in view. Effects
  are large, and can be extreme when the feature space is wide relative to *n*.

The L1a/L1b split is a prediction that can be wrong. If L1a's inflation is shown
**equivalent to zero** under the test in §6.6 (not merely indistinguishable from it),
the two should be merged. That outcome is reportable, not a failure.

Synthetic oversampling before splitting also shows up partly as L2, since the generated
points are near-duplicates of training rows. Interactions between types are measured,
not assumed away (§6.5).

### L2: duplicate contamination

"Duplicate" needs an explicit identity criterion. Three tiers are tested separately:
exact record match, key-field match with differing non-key fields, and near-duplicate
above a stated similarity threshold. The threshold is a declared audit parameter, never
an implicit default.

The **Kaggle Alzheimer's 4-class** corpus is the benchmark for this type, and its
duplicate structure is measured: across 44,000 images there are 462 redundant files by
exact hash, and 1,386 near-duplicate clusters covering 3,549 images (8.07%), each
cluster confined to a single class (`docs/decisions/0001`). Both figures give an
empirical severity axis. The near-duplicate count depends on the signature. It uses
exact equality on a 256-bit perceptual hash (`duplicates.py`), with no pixel-wise
confirmation step, and a weaker signature inflates it severalfold. This is why §12
still defers the operative threshold. OASIS-1 gives a structurally different instance
of the same type: its four MPRAGE acquisitions per session are near-duplicates by
acquisition rather than by augmentation.

### L3: group leakage

L3 requires the dataset's **grouping key**, which is a mandatory field of every
`data/MANIFEST.md` entry for this reason. A dataset with no grouping key is out of
scope for L3 rather than assumed i.i.d.

Only OASIS-1 supports it. Its subject ID is explicit, and each session holds four
MPRAGE acquisitions, which is the severity axis available. The 20 repeat-session
subjects that would widen it appear in the metadata but have no imaging in the present
subset. The Kaggle corpus carries no patient identifier: 38 of its 44,000 files have
resolvable augmentation lineage, and none of those links an image to a patient, so it
is `undecidable` for L3 (§8), not clean.

*Superseded:* cross-linking to OASIS-1 recovers subject identities for the Kaggle
corpus, so it is no longer `undecidable` for L3 (`docs/decisions/0003`, `0004`,
`0006`).

### L4: temporal leakage *(out of scope)*

Two failures would be tested if the data allowed: **split-order** violations (random
splitting of time-ordered data) and **feature-construction** violations (a feature
whose value at time *t* uses information from after *t*, e.g. a centered rather than
trailing window statistic). The second survives a correct chronological split and is
the more dangerous of the two.

Neither can be instrumented on this benchmark, for the reasons in §3. The type is
defined and left untested. `005-temporal-split` is not run and, following
`experiments/README.md`, keeps its number with a record of why it was dropped.

### L5: illegitimate features

The only type that cannot be decided from data structure alone; it depends on the
declared deployment information set (§2). Injection is by construction: a synthetic
feature correlated with the target at a controlled strength stands in for a real
post-outcome proxy. This keeps severity controllable at the cost of realism (§9).

### L6: selection leakage

No single run is leaky; the leak accumulates over repeated evaluations. Severity is the
number of test-set evaluations, and the expected signature is inflation that grows with
that count while true performance stays flat.

---

## 6. Quantification protocol

### 6.1 The reference set

Each dataset is partitioned once, before any experiment, into a working set and a
**reference set** `D_ref`. The reference set is:

- disjoint from the working set by subject and deduplicated, i.e. clean with respect
  to L2 and L3 at once. The temporal criterion is dropped along with L4 (§3);
- never used for fitting, tuning, threshold selection or any other decision;
- read exactly once per experiment, at the end.

`D_ref` is the measuring instrument. Every quantity below is defined against it, and
its indices are committed to `data/processed/splits/` so the partition can be audited
afterwards. (The OASIS-1 partition was rebuilt once, when the cohort grew to the full
release; see `docs/decisions/0005`.)

Built this way, `D_ref` is clean but also **systematically harder** than the working
set: it shares no subjects, so every model, leaky or clean, scores lower on it than on
a test split drawn from the working set. That gap is a property of the instrument, not
evidence of leakage, and §6.3 is designed to cancel it.

**Only OASIS-1 can host a reference set.** The Kaggle corpus has no patient key, so a
partition of it can be made duplicate-disjoint but never subject-disjoint, and a
reference set that may share a patient with the working set is not an instrument. This
constraint fixes the dataset roles in §6.5.

### 6.2 Arms

For a fixed dataset, model family and leakage type, two pipelines are run that differ
in exactly one mechanism:

- **Clean arm** `P_clean`: correct handling of the mechanism under test.
- **Leaky arm** `P_leak`: the mechanism violated at severity ρ.

Everything else is held fixed: the same working-set partition, seed, hyperparameter
grid and search budget.

What "held fixed" means depends on where the mechanism sits:

- **L1, L5, L6.** The violation happens before or after splitting, never during it, so
  the realized train/test split is identical across arms, index for index.
- **L2 and L3.** The split is the mechanism under test, so the arms cannot share one:
  a subject-wise split and a random split are different objects. Pairing is defined one
  level up, at the **base partition and seed**. Both arms draw from the same working
  set with the same seed, and only the split procedure differs.

For L2 and L3, "otherwise identical" is a claim about the base partition, never about
the realized split indices. §6.3 records what this costs.

### 6.3 The four quantities

| Symbol | Definition | Reads |
|---|---|---|
| `R_leak` | Score the leaky arm reports, computed the way that pipeline would compute it | Its own contaminated test set |
| `R_clean` | Score the clean arm reports, computed the way that pipeline would compute it | Its own held-out test set |
| `T_leak` | Score of the leaky arm's fitted model | `D_ref` |
| `T_clean` | Score of the clean arm's fitted model | `D_ref` |

`R_leak − T_leak` is **not** a valid estimate of inflation. Its two terms are computed
on samples from different distributions (§6.1), so the difference adds leakage
optimism to the instrument offset. For L3 the offset is plausibly the larger of the
two, since a subject-disjoint reference set is much harder than a test split that
shares subjects. The naive estimator would then be least trustworthy exactly where the
effect is expected to be largest.

The clean arm measures that offset directly, so inflation is estimated as a
**difference in differences**:

- **Inflation** `Δ_inf = (R_leak − T_leak) − (R_clean − T_clean)`: how much the leaky
  pipeline's reported number overstates what its model achieves, net of the offset
  common to both arms. This is the primary harm: the estimate is wrong.
- **Degradation** `Δ_deg = T_clean − T_leak`: how much worse the leaky procedure's
  model is. Both terms use the same instrument, so no correction is needed. It can be
  zero, or negative when leakage happens to help.
- **Total overstatement** `Δ_tot = Δ_inf − Δ_deg = R_leak − R_clean`: the gap between
  what a leaky study and a correct study would report.

That `Δ_tot` reduces to `R_leak − R_clean` is a check on the scheme: total
overstatement is the difference between the two numbers the two studies would report,
and needs no reference set. `D_ref` is what splits it into estimate corruption and
model damage.

**Identifying assumption.** The difference in differences is valid only if the
working-set-to-`D_ref` offset is common to both arms. By §6.2 this holds by
construction for L1, L5 and L6, where the arms share a realized test split. For L2 and
L3 it is an assumption, because the arms' test sets differ in composition. For those
two types the residual confound is bounded, not eliminated (§9).

All three deltas must be reported. A single "leakage gap" conflates a corrupted
estimate with a damaged model, and the two need different remedies.

**Standardized inflation.** For metrics bounded above by 1, also report
`Δ_inf / (1 − T_leak)`, the fraction of remaining headroom that the leak fabricates.
This makes 0.02 AUROC comparable between an easy dataset and a hard one.

### 6.4 Dose-response

Severity ρ is swept over at least five levels per type, including ρ = 0, which must
reproduce the clean arm within noise. The ρ = 0 check is a self-test of the harness: if
the arms differ when nothing has been injected, the comparison is confounded and the
cell is discarded, not reported.

### 6.5 Design

Leakage effects depend on the dataset, the model and *n*, so the unit of analysis is
the cell:

```
(dataset × model family × leakage type × severity × seed)
```

The two benchmark datasets have different roles, fixed by what each can instrument:

- **OASIS-1: primary quantification dataset.** Its explicit subject ID makes §6.1's
  reference set possible, so every Δ is measured on it. The imaging subset in hand
  covers 39 subjects of the cohort's 416, which limits precision (§6.6). *Superseded:*
  the full 416-subject release is now used (`docs/decisions/0005`).
- **Kaggle Alzheimer's 4-class: duplicate benchmark only.** With no patient key, it
  hosts no reference set and contributes no Δ. Its role is L2: a large corpus with
  measured exact and near-duplicate structure, used for detector evaluation (§7.2) and
  reported descriptively. The missing key is itself an audit finding, not only a
  constraint on the design: a widely used public benchmark in this family ships with
  no way to check it for patient-level leakage (`docs/decisions/0002`). *Superseded:*
  patient identities were later recovered by cross-linking to OASIS-1
  (`docs/decisions/0003`).

Neither dataset may be used before it has a `data/MANIFEST.md` entry.

Model family is a **blocking factor**, not a nuisance to average over. Dataset can no
longer be one: with quantification resting on OASIS-1 alone, that factor has one
level, and the intended between-dataset generalization is unavailable. Results are
reported as a distribution of Δ across the remaining cells, with the marginal effect of
each factor. A single number for "how bad is leakage" is not supportable, and with one
quantification dataset the effect sizes must be stated as conditional on OASIS-1, not
as characteristic of leakage in general.

Types are tested one at a time against the baseline (see `experiments/README.md`).
Pairwise interactions are measured only for L1b×L2 and L3×L2, where a shared mechanism
gives a specific reason to expect one.

### 6.6 Uncertainty

- **20 seeds** per cell, paired: arms share a seed, so both use the same base
  partition and initialization, with "same" meaning what §6.2 defines per type.
- Δ is computed **within seed, then aggregated**: a paired difference, never a
  difference of separately averaged scores.
- **BCa bootstrap 95% intervals** over the paired per-seed differences.
- Effects are reported as intervals. No null-hypothesis significance tests and no
  p-value thresholds: since the seed count is under our control, *n* is a budget
  decision, and "significant" would describe compute rather than leakage.
- **Smallest effect size of interest (SESOI): 0.01 AUROC**, or the per-metric
  equivalent, fixed before any run. A smaller effect may be real but does not change
  what a practitioner should do, and is treated as negligible.
- **Precision is bounded by the cohort, not the seed count.** The OASIS-1 imaging
  subset holds 39 subjects (§6.5; see `docs/decisions/0005` for the full cohort), and
  seeds resample the pipeline, not the cohort. A cell that cannot resolve equivalence
  against the SESOI may not be fixable by adding seeds; such cells stay undecided
  (§12).
- **A wide interval is not evidence of absence.** Declaring an effect negligible, above all
  the L1a merge in §5, requires an **equivalence test**: the 90% interval
  on Δ must lie entirely within ±SESOI. An interval that merely contains zero
  establishes nothing; the same reasoning that rules out p-values rules out reading a
  null from an imprecise interval. Seeds are added for any cell too imprecise to decide
  equivalence; a cell still undecided at the budget ceiling is reported as
  **undecided**, never as null.

### 6.7 Metrics

The primary metric is fixed per task type before any run: AUROC for binary
classification with macro-F1 secondary; RMSE for regression with R² secondary. Both
arms are always scored with the same metric on the same instrument. For
threshold-dependent metrics, the threshold is chosen on training data only; choosing it
on test data is itself L6.

---

## 7. Detection protocol

Quantification needs both arms. A practitioner auditing a real study has only one.
This section covers what can be recovered from a single pipeline.

### 7.1 Detector families

| Family | Evidence used | Targets |
|---|---|---|
| **Structural** | Split indices, subject keys, content hashes | L2, L3 |
| **Fit-scope tracing** | Which rows each transform's fit observed | L1a, L1b |
| **Statistical** | Per-feature target association, ablation, permutation | L5 |
| **Behavioral** | Metric trajectories across runs and evaluations | L6 |
| **Anomaly** | Implausibly high scores relative to a task's known range | Any (weak, triage only) |

Structural and fit-scope detectors are decidable: they inspect what happened and answer
yes or no. Statistical and behavioral detectors are inferential and have error rates,
so they are reported with a confidence level, never as a bare verdict.

### 7.2 Validating detectors

A detector is credible only if it has been run against pipelines with known ground
truth, which is what §6 produces.

- **Positive controls:** the leaky arms, at every severity level.
- **Negative controls:** the clean arms. A detector that fires on these is worse than
  none, because it teaches practitioners to ignore it.
- **Metrics:** detection rate per type as a function of ρ; false-positive rate on clean
  arms; and the **minimum detectable severity** ρ*, the smallest ρ at which detection
  rate exceeds 0.8 while the clean-arm false-positive rate stays under 0.05.
- **Baselines:** every detector is compared with two references: a trivial
  always-clean detector, which sets the floor implied by the control set's class
  balance, and the best existing tool for that type (pipeline linters and
  data-validation frameworks for L1; off-the-shelf duplicate and near-duplicate search
  for L2). Where no prior tool exists for a type, this is stated explicitly rather than
  left as an implied baseline of zero. A detection rate without a baseline is not a
  result.

ρ* is the headline number. "We detect leakage" is not a claim; "we detect group leakage
once 12% of groups span the split" is.

### 7.3 Held-out validation

Detector thresholds are tuned on a designated subset of datasets and reported on the
rest, which is never used during detector development. Tuning and reporting on the same
datasets would be selection leakage in a study of leakage.

### 7.4 Organic leakage validation

This is the central empirical validation for any claim about real benchmarks rather
than the synthetic benchmark §6 builds (`docs/decisions/0002`). Everything in §7.2 is
injected leakage, which §9 concedes is more regular than real leakage. A detector
validated only on its authors' own injections has been shown to work on the mechanism
that generated them and nothing else.

A second, independent stage is therefore required, against **organic leakage**:
published pipelines whose leakage was identified and documented by someone else. Each
case enters as a reproduction of the original pipeline plus a citation to that
independent identification. Detectors run on it at exactly the thresholds calibrated in
§7.3, with no per-case tuning, which would destroy the cases' value as held-out
evidence.

Two rules follow:

1. Organic results are **reported separately** and never pooled with §7.2. Injected and
   organic detection rates measure different things, and averaging them hides the one
   a practitioner cares about.
2. Detection claims are limited to their evidence. On injected controls alone, the
   claim is "detects injected leakage of known form at severity ρ*", a statement about
   the benchmark, not about practice, and it must be worded that way. The claim that
   LeakAudit detects leakage in real studies is supported **only** by organic cases.

How many organic cases are needed for the broader claim is deferred (§12). The stage
itself is not: rule 2 determines which of the two claims can be made.

---

## 8. Reporting standard

Every audited pipeline produces a structured report (data, not prose; see
`outputs/README.md`) containing:

1. **Declared deployment information set** (§2). Required; the audit is refused
   without it.
2. **Verdict per type:** clean / leaky / undecidable, with the evidence and the
   detector family that produced it. *Undecidable* is a valid outcome, not a failure: a
   dataset with no grouping key cannot be checked for L3, and saying so is more
   accurate than assuming independence.
3. **Severity estimate** where quantifiable, with its interval.
4. **Expected inflation** from the §6 tables for that leakage type, dataset scale and
   model family, flagged as an extrapolation, not a measurement of the audited study.
5. **Provenance:** git commit, seed, resolved config path and reference-set identifier.

Point 4 matters most. The report must not imply that the audited study's inflation has
been measured; comparable pipelines were measured and the estimate is transferred.

---

## 9. Threats to validity

| Threat | Mitigation | Residual risk |
|---|---|---|
| Injected leakage is more regular than real leakage | Severity sweeps; real subject grouping from OASIS-1 and measured duplicate structure from the Kaggle corpus | Real L5 proxies are subtler than synthetic ones, so L5 effect sizes are likely **upper bounds** |
| Effects are dataset-specific | **None available.** Quantification rests on OASIS-1 alone (§6.5), so between-dataset blocking is gone | Every effect size is conditional on one cohort of 39 subjects (416 after `docs/decisions/0005`). This is the main external-validity limit and must be stated, not glossed over |
| Effects are model-specific | Multiple model families per cell | Deep architectures on modalities outside §3 are untested |
| `D_ref` is itself contaminated | Built clean with respect to L2 and L3 jointly; indices committed and reviewable | An undetected contaminant in `D_ref` biases every number in the study. This is the largest correctness risk |
| The `D_ref` offset is not common to both arms | Difference-in-differences estimator (§6.3); a shared realized test split makes the assumption exact for L1, L5, L6 | For L2 and L3 the arms' test sets differ in composition, so the offset cancels only approximately |
| Detectors overfit our injections | Held-out dataset split for thresholds (§7.3); organic stage run at frozen thresholds (§7.4) | Held-out datasets do not address held-out *mechanisms*. §7.4 is the only evidence that bears on real leakage signatures, which is why claims are limited to it |
| Our own code leaks | Property tests asserting that no subject crosses a fold and no duplicate spans the split; positive-control tests per detector | Covered by the test conventions in `tests/README.md` |

The `D_ref` row matters most. Everything in §6 is measured against that instrument, so
an error there is not one wrong result but a systematically wrong study.

---

## 10. Reproducibility requirements

1. Every reported number traces to an experiment ID, a resolved config, a git commit
   and a seed. A number missing any of the four is not citable.
2. Reference-set indices are committed. A result whose `D_ref` cannot be reconstructed
   is void.
3. Hypotheses are written before runs (`experiments/README.md`). The directional
   predictions are: `Δ_inf > SESOI` for all five tested types, and `Δ_deg` equivalent
   to zero for L1a and L6. `Δ_inf` always means the corrected quantity of §6.3, never
   the naive difference. They are recorded here in advance so that they can fail; §2
   states estimate corruption as a condition rather than a definition so that the first
   prediction stays an empirical claim.
4. Abandoned experiments keep their number and record why.

---

## 11. Decisions fixed by this document

Each of these closed off a real alternative:

| Decision | Rejected alternative |
|---|---|
| Leakage defined relative to a declared deployment information set | A dataset-intrinsic definition (undecidable for L5) |
| Foundation-model benchmark contamination excluded | Including it (no buildable clean counterfactual) |
| Inflation and degradation reported separately | A single leakage-gap number (conflates two different harms) |
| Inflation estimated as a difference in differences | The naive `R_leak − T_leak` (confounds leakage with the reference-set offset) |
| SESOI fixed in advance; equivalence testing required for any null claim | Reading a zero-containing interval as evidence of no effect |
| Organic-leakage validation required and reported separately | Injected controls only (supports claims about the benchmark, not about practice) |
| Detectors reported against baselines | Bare detection rates (uninterpretable without a floor) |
| L4 removed from scope on the verified absence of any temporal key | Testing it on a surrogate ordering (would measure an artifact of the surrogate) |
| OASIS-1 as the sole quantification dataset | Quantifying on Kaggle as well (its reference set cannot be made subject-disjoint) |
| Kaggle repositioned as the L2 duplicate benchmark | Dropping it (it has measured duplicate structure no other source here provides) |
| Severity swept, never binary | Leaky/clean only (yields detectors useless at realistic severities) |
| Interval estimates over paired seeds | Significance tests (*p* would measure the compute budget) |
| Dataset and model as blocking factors | Averaging to one headline number (not supportable) |
| `undecidable` as a valid verdict | Defaulting to `clean` (silently assumes independence) |

---

## 12. Deferred

Not decided here; each needs its own record before it affects any result:

- How §7.3's tuning/reporting separation works now that quantification rests on a
  single dataset. Splitting OASIS-1 by subject is the obvious candidate.
- Which model families populate the design (§6.5).
- The near-duplicate similarity threshold per data modality (L2).
- How many organic leakage cases §7.4 needs to support the practice-level detection
  claim, and the criteria for admitting cases.
- Whether L1a stays a separate type or merges into L1b (§5). The merge requires an
  equivalence test against the SESOI (§6.6), never an interval that merely contains
  zero; if the cells cannot resolve equivalence at the seed ceiling, the question stays
  open.

---

## 13. Literature anchors

Recurring reference points for related work. These are unverified leads; following
`literature/README.md`, none is cited until it has a PDF, a note in
`literature/notes/`, and a row in `survey.md` with verbatim quotes.

- Kaufman, Rosset & Perlich: leakage in data mining (formulation, detection,
  avoidance). The formulation this taxonomy extends.
- Kapoor & Narayanan: leakage and the reproducibility crisis in ML-based science.
  Closest prior work; establishes prevalence across fields. It surveys and categorizes
  rather than measuring effect sizes under controlled injection, which is the gap
  LeakAudit targets.
- Roberts et al.: methodological failures in COVID-19 prognostic ML from imaging.
  Source of real-world L2 and L3 instances.
- Whalen et al.: pitfalls of machine learning in genomics. Real-world grounding for L3.
