# Methodology — The LeakAudit Protocol

**Status:** finalized. Changes to this document require a dated record in
`docs/decisions/` explaining what changed and why.

This document fixes *what* LeakAudit tests and *how* it tests it. It is binding on
`src/leakaudit/`, on every experiment in `experiments/`, and on the wording of the
paper. It deliberately contains no implementation.

---

## 1. Purpose

LeakAudit answers three questions, in order:

1. **Definition.** Which pipeline construction errors constitute data leakage, stated
   precisely enough that a given pipeline can be classified as leaky or clean?
2. **Quantification.** For each leakage type, how much does it inflate the performance
   a study would report — and does it also make the resulting model worse?
3. **Detection.** Can leakage be detected automatically from a pipeline and its
   artifacts, without access to a clean counterfactual, and at what sensitivity?

Detection — specifically, auditing real, published benchmarks for the leakage they
actually contain (§7.4) — is this protocol's primary empirical contribution: the
question a practitioner reusing a public benchmark needs answered. Quantification
exists to validate that contribution, not to compete with it: a detector is only
credible once §7.2's controlled injection has shown it catches leakage of known
severity and stays silent on clean data, and the resulting effect-size estimates supply
the calibration an organically discovered finding needs to be interpreted. For a paper
applying this protocol to audit a specific benchmark family, §7.4's organic validation
against that family's own real, documented leakage is the headline result; §6's
injected quantification is reported as supporting evidence that the detector and
estimator behave correctly, not as a second, competing headline (`docs/decisions/0002`).

---

## 2. Operational definition

> **Leakage** occurs when information that would be unavailable at deployment time
> influences either the fitting of a model or the selection among models, such that
> the study's reported performance estimate is no longer a valid estimate of
> deployment performance.

Three consequences of this definition, all of which the protocol relies on:

- **Leakage is a property of a pipeline, not of a dataset.** The same table can be
  used leakily or cleanly. Audits therefore take a pipeline plus its data as input,
  never a dataset alone.
- **The harm is to the *estimate* first.** Leakage corrupts the reported number
  whenever the leaked information is predictive on the evaluation distribution — a
  condition that can fail, and stating it as a condition rather than as part of the
  definition is what keeps §10.3's directional predictions falsifiable. Whether
  leakage also degrades the fitted model is a separate, measurable question. §6 keeps
  these apart because conflating them is the most common error in the existing
  literature.
- **"Unavailable at deployment" requires a stated deployment scenario.** A feature is
  not leaky in the abstract. Every audited pipeline must declare its intended
  inference-time information set; without one, leakage is undecidable. This
  declaration is a required field of the audit input (§8).

---

## 3. Scope

**In scope.** Supervised learning on grouped/repeated-measures data — concretely,
structural MRI with subject-level grouping — where the analyst controls the full
pipeline from raw records to reported metric. Time-indexed data was in scope until the
benchmark was inspected; see the temporal-leakage row below.

**Out of scope**, and why:

| Excluded | Reason |
|---|---|
| Benchmark contamination of pretrained foundation models | The training corpus is unobservable, so the counterfactual clean arm of §6 cannot be constructed. Different problem, different method. |
| Adversarial or deliberate result manipulation | LeakAudit assumes good-faith pipelines containing mistakes. Detectors tuned against an adversary are a different threat model. |
| Distribution shift between study and deployment | Excluded as an *object of study*: it is not an information-availability violation — the pipeline is honest, the world moved. It is not absent from the protocol, however. §6.1's reference set is deliberately shifted relative to the working set, so shift enters every measurement as a nuisance term, and §6.3's estimator exists to cancel it. |
| Label noise and annotation error | Corrupts the target, not the train/test information boundary. |
| Temporal leakage (L4) | Removed on verified evidence rather than on principle: neither benchmark dataset carries a temporal key. The Kaggle corpus has no EXIF block and no metadata file; OASIS-1 exposes no acquisition date in its spreadsheet or its per-subject records, and its `Delay` field covers only the 20 repeat-session subjects, none of which have imaging in the present subset. With no temporal key there is no correct chronological split, so neither arm of §6.2 can be constructed. |

Excluding the first row is the most consequential scoping decision here: it keeps the
audit falsifiable, because every claim can be checked against a pipeline whose clean
version we can actually build and run.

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
direction. That is the unifying mechanism, and it is why the taxonomy is closed rather
than an open-ended list of anecdotes.

---

## 5. Taxonomy

Six types are defined; **five are tested**. L4 is kept in the taxonomy for completeness
and marked out of scope in §3, because the benchmark cannot instrument it. For a paper
auditing patient-level leakage in a specific benchmark family, **L2 (duplicate
contamination) and L3 (group/patient leakage) are this protocol's applied focus** — the
two types with direct real-world instances in that family; L1, L5, and L6 remain part
of the taxonomy's completeness claim, not the object of a single-benchmark-family audit
(`docs/decisions/0002`). Each tested
type has a **severity parameter** — a continuous or ordinal knob that controls how much
leakage is injected — because a detector that only works on totally-corrupted pipelines
is useless in practice. Dose–response is mandatory (§6.4).

| ID | Type | Mechanism | Severity parameter | Experiment |
|---|---|---|---|---|
| **L1** | Fit-scope violation | Transform statistics estimated on data spanning the split | Fraction of test rows included in the fit | `003-preprocessing-before-split` |
| **L2** | Duplicate contamination | Identical or near-identical records land in both train and test | Fraction of test rows with a train duplicate; similarity threshold | `004-duplicate-contamination` |
| **L3** | Group leakage | Records sharing an entity (subject, site, session) cross the split | Fraction of groups spanning folds | `002-subject-wise-split` |
| **L4** | Temporal leakage | Training data postdates test data, or features encode the future | *(no temporal key available)* | *out of scope (§3)* |
| **L5** | Illegitimate features | A feature is a proxy for, or a consequence of, the target | Predictive strength of the injected proxy | `006-target-leakage-features` |
| **L6** | Selection leakage | The test set influences tuning, early stopping, or model choice | Number of evaluations against the test set | `007-test-set-reuse` |

`001-baseline-random-split` is the clean control against which the five tested types are
compared.

### L1 — Fit-scope violation

Split into two sub-cases, because they behave differently and prior work routinely
merges them:

- **L1a, label-independent:** scaling, imputation, PCA, vocabulary construction, and
  embedding fitting estimated over train+test features. Uses no test labels. Effects
  are typically small but nonzero, and grow as *n* shrinks.
- **L1b, label-dependent:** feature selection, target/impact encoding, and class
  rebalancing (e.g. synthetic oversampling) computed with test labels in view. Effects
  are large and can be extreme when the feature space is wide relative to *n*.

The L1a/L1b distinction is a prediction the protocol makes and can be wrong about: if
L1a's inflation is shown **equivalent to zero** under the test in §6.6 — not merely
indistinguishable from it — the taxonomy should collapse them. That outcome is
reportable, not a failure.

Note that synthetic oversampling before splitting manifests partly as L2 — the
generated points are near-duplicates of training rows. Interaction effects between
types are measured, not assumed away (§6.5).

### L2 — Duplicate contamination

Requires an explicit identity criterion, since "duplicate" is not self-defining.
Three tiers are tested separately: exact record match, key-field match with differing
non-key fields, and near-duplicate above a stated similarity threshold. The threshold
is a declared parameter of the audit, never an implicit default.

The **Kaggle Alzheimer's 4-class** corpus is the benchmark for this type, and its
duplicate structure is measured rather than assumed: across 44,000 images there are 462
redundant files by exact hash, and 1,386 near-duplicate clusters covering 3,549 images
(8.07%), with every cluster confined to a single class (`docs/decisions/0001`). Both
figures supply an empirical severity axis. The near-duplicate count is signature-dependent
— it is exact equality on a 256-bit perceptual hash (`duplicates.py`), with no pixel-wise
confirmation step implemented, and a weaker signature inflates it severalfold — which is
precisely why §12 still defers the operative threshold. OASIS-1 contributes a structurally different instance of the same
type, since its four MPRAGE acquisitions per session are near-duplicates by acquisition
rather than by augmentation.

### L3 — Group leakage

Requires the dataset's **grouping key** — already a mandatory field of every
`data/MANIFEST.md` entry, which is why that field exists. A dataset with no grouping
key is out of scope for L3 rather than assumed to be i.i.d.

Only OASIS-1 supports it. Its subject ID is explicit, and each session holds four
MPRAGE acquisitions, which is the severity axis actually available: the 20
repeat-session subjects that would widen it appear in the metadata but have no imaging
in the present subset. The Kaggle corpus carries no patient identifier of any kind —
38 of its 44,000 files have resolvable augmentation lineage, and none of those links an
image to a patient — so it is `undecidable` for L3 (§8), not clean.

### L4 — Temporal leakage *(out of scope)*

Two distinct failures would be tested if the data permitted: **split-order** violations
(random splitting of time-ordered data) and **feature-construction** violations (a
feature whose value at time *t* incorporates information from after *t*, e.g. a window
statistic centered rather than trailing). The second survives a correct chronological
split and is therefore the more dangerous of the two.

Neither is instrumentable on this benchmark, for the verified reasons recorded in §3.
The type is defined and left untested. `005-temporal-split` is not run and, per
`experiments/README.md`, keeps its number and records why it was dropped.

### L5 — Illegitimate features

The only type that cannot be decided from data structure alone — it depends on the
declared deployment information set (§2). Injection is by construction: a synthetic
feature correlated with the target at a controlled strength is added, standing in for
the real-world post-outcome proxy. This keeps severity controllable at the cost of
realism, a tradeoff recorded in §9.

### L6 — Selection leakage

Distinct from the others in that no single run is leaky; the leak accumulates across
repeated evaluations. Severity is the number of test-set evaluations, and the expected
signature is inflation that grows with that count while true performance stays flat.

---

## 6. Quantification protocol

### 6.1 The reference set

Each dataset is partitioned once, before any experiment, into a working set and a
**reference set** `D_ref`. The reference set is:

- disjoint from the working set by subject and deduplicated — i.e. clean with respect to
  L2 and L3 simultaneously. The temporal criterion is dropped along with L4 (§3);
- never used for fitting, tuning, threshold selection, or any decision;
- read exactly once per experiment, at the end.

`D_ref` is the protocol's measuring instrument. Every quantity below is defined against
it, and its indices are committed to `data/processed/splits/` so the partition is
auditable after the fact.

Constructing it this way makes it clean but also **systematically harder** than the
working set: it shares no subjects, so every model — leaky or clean — scores lower on it
than on a test split drawn from the working set. That gap is a property of the
instrument, not evidence of leakage, and §6.3 is built to cancel it rather than to
report it.

**Only OASIS-1 can host a reference set.** The Kaggle corpus has no patient key, so a
partition of it can be made duplicate-disjoint but never subject-disjoint, and a
reference set that may share a patient with the working set is not an instrument. That
constraint, not a preference, is what fixes the dataset roles in §6.5.

### 6.2 Arms

For a fixed dataset, model family, and leakage type, two pipelines are run that differ
in exactly one mechanism:

- **Clean arm** `P_clean` — correct handling of the mechanism under test.
- **Leaky arm** `P_leak` — the mechanism violated at severity ρ.

Everything not under test is held fixed: the same working-set partition, the same seed,
the same hyperparameter grid, the same search budget.

What "held fixed" can mean depends on where the mechanism sits, and the two cases must
not be conflated:

- **L1, L5, L6** — the violation happens before or after splitting, never during it, so
  the realized train/test split is identical across arms, index for index.
- **L2 and L3** — the split *is* the mechanism under test, so the arms cannot share
  one: a subject-wise split and a random split are different objects by construction.
  Pairing is therefore defined one level up, at the **base partition and seed** — both
  arms draw from the same working set with the same seed, and the split procedure is
  the single thing that differs.

For the second group, any claim that the arms are "otherwise identical" is a claim
about the base partition, never about the realized split indices. §6.3 records what
this costs.

### 6.3 The four quantities

| Symbol | Definition | Reads |
|---|---|---|
| `R_leak` | Score the leaky arm reports, computed the way that pipeline would compute it | Its own contaminated test set |
| `R_clean` | Score the clean arm reports, computed the way that pipeline would compute it | Its own held-out test set |
| `T_leak` | Score of the leaky arm's fitted model | `D_ref` |
| `T_clean` | Score of the clean arm's fitted model | `D_ref` |

`R_leak − T_leak` is **not** a valid estimate of inflation, and treating it as one is
the easiest way to get this protocol wrong. Its two terms are computed on different
samples from deliberately different distributions (§6.1), so the difference sums
leakage optimism with the instrument offset. For L3 the offset is plausibly the larger
of the two, since a subject-disjoint reference set is markedly harder than a test split
that shares subjects — which would make the naive estimator least trustworthy exactly
where the effect is expected to be largest.

The clean arm measures that offset directly, so inflation is estimated as a
**difference in differences**:

- **Inflation** `Δ_inf = (R_leak − T_leak) − (R_clean − T_clean)` — how much the leaky
  pipeline's reported number overstates what that model actually achieves, net of the
  offset common to both arms. This is the headline harm: the estimate is wrong.
- **Degradation** `Δ_deg = T_clean − T_leak` — how much worse the leaky procedure's
  model actually is. Both terms read the same instrument, so this one needs no
  correction. Can be zero, or negative when leakage incidentally helps.
- **Total overstatement** `Δ_tot = Δ_inf − Δ_deg = R_leak − R_clean` — the gap between
  what a leaky study would claim and what a correct study would claim.

That `Δ_tot` collapses to `R_leak − R_clean` is a useful check on the whole scheme: the
corrected total overstatement is exactly the difference between the two numbers the two
papers would print, and it needs no reference set at all. `D_ref` is what splits that
difference into its estimate-corruption and model-damage components.

**Identifying assumption.** The difference in differences is valid only if the
working-set-to-`D_ref` offset is common to both arms. Per §6.2 this holds by
construction for L1, L5, and L6, where the arms share a realized test split. For L2 and
L3 it is an assumption rather than a guarantee, because the arms' own test sets differ
in composition — a subject-wise split and a random split draw different test sets from
the same working set. For those two types the residual confound is bounded, not
eliminated, and §9 records it as such.

Reporting all three deltas is required. A single "leakage gap" number conflates a
corrupted estimate with a damaged model, and the two call for different remedies.

**Standardized inflation.** For metrics bounded above by 1, also report
`Δ_inf / (1 − T_leak)` — the fraction of remaining headroom that the leak fabricates.
This is what makes 0.02 AUROC comparable across an easy dataset and a hard one.

### 6.4 Dose–response

Severity ρ is swept over at least five levels per type, including ρ = 0, which must
reproduce the clean arm within noise. That ρ = 0 check is a self-test of the harness:
if the arms differ when nothing has been injected, the comparison is confounded and
the cell is discarded rather than reported.

### 6.5 Design

Leakage effects are not constants — they depend on the dataset, the model, and *n*.
The unit of analysis is therefore the cell:

```
(dataset × model family × leakage type × severity × seed)
```

The two benchmark datasets play different roles, fixed by what each can actually
instrument:

- **OASIS-1 — primary quantification dataset.** Its explicit subject ID is what makes
  §6.1's reference set constructible, so every Δ in the study is measured on it. The
  imaging subset in hand covers 39 subjects of the cohort's 416, which is the binding
  constraint on precision (§6.6).
- **Kaggle Alzheimer's 4-class — duplicate benchmark only.** Having no patient key, it
  hosts no reference set and contributes no Δ. Its role is L2: a large corpus with
  measured exact- and near-duplicate structure, used for detector evaluation (§7.2) and
  reported descriptively. That absence is itself a first-class audit finding, not merely
  a constraint on this protocol's design: a widely used public benchmark in this family
  ships with no means of checking it for patient-level leakage at all, which is exactly
  the kind of fact an audit of this benchmark family exists to surface
  (`docs/decisions/0002`).

Neither may be used before it has a `data/MANIFEST.md` entry.

Model families remain a **blocking factor**, not a nuisance to average over. Datasets no
longer can be: with quantification resting on OASIS-1 alone, that factor has one level,
and the between-dataset generalization the design was meant to supply is unavailable.
Results are reported as a distribution of Δ across the remaining cells, with the
marginal effect of each factor stated. A single headline number for "how bad is leakage"
remains unsupportable — and with one quantification dataset the paper must state that
its effect sizes are conditional on OASIS-1 rather than characteristic of leakage in
general.

Types are tested one at a time relative to the baseline (per `experiments/README.md`).
Pairwise interactions are measured only for L1b×L2 and L3×L2, where a shared mechanism
gives specific reason to expect one.

### 6.6 Uncertainty

- **20 seeds** per cell, paired: arms share a seed, so the same base partition and
  initialization are used in both — with "same" carrying the per-type meaning fixed in
  §6.2.
- Δ is computed **within seed, then aggregated** — a paired difference, never a
  difference of independently-averaged scores.
- **BCa bootstrap 95% intervals** over the paired per-seed differences.
- Effects are reported as intervals. No null-hypothesis significance tests and no
  p-value thresholds: with seeds under our control, *n* is a budget decision, which
  makes "significant" a statement about compute rather than about leakage.
- **Smallest effect size of interest (SESOI): 0.01 AUROC**, or its per-metric
  equivalent, fixed before any run. Below this an effect may be real but does not change
  what a practitioner should do, and the protocol treats it as negligible.
- **Precision is bounded by the cohort, not the seed count.** The OASIS-1 imaging subset
  holds 39 subjects (§6.5), and seeds resample the pipeline rather than the cohort. A
  cell that cannot resolve equivalence against the SESOI may therefore not be rescuable
  by raising the seed count at all; per §12 such cells stay undecided.
- **A wide interval is not evidence of absence.** Declaring any effect negligible —
  most consequentially the L1a collapse in §5 — requires an **equivalence test**: the
  90% interval on Δ falling entirely within ±SESOI. An interval that merely contains
  zero establishes nothing, because the same rejection of *p*-values that motivates
  interval reporting also forbids reading a null out of an imprecise one. Seeds are
  increased for any cell too imprecise to decide equivalence either way; a cell still
  undecided at the budget ceiling is reported as **undecided**, never as null.

### 6.7 Metrics

The primary metric is fixed per task type before any run: AUROC for binary
classification, macro-F1 secondary; RMSE for regression, R² secondary. Both arms are
always scored with the same metric on the same instrument. Where a metric is
threshold-dependent, the threshold is selected on training data only — selecting it on
test data is itself L6 and would contaminate the measurement.

---

## 7. Detection protocol

Quantification needs both arms. A practitioner auditing a real study has only one. §7
covers what can be recovered from a single pipeline.

### 7.1 Detector families

| Family | Evidence used | Targets |
|---|---|---|
| **Structural** | Split indices, subject keys, content hashes | L2, L3 |
| **Fit-scope tracing** | Which rows each transform's fit observed | L1a, L1b |
| **Statistical** | Per-feature target association, ablation, permutation | L5 |
| **Behavioral** | Metric trajectories across runs and evaluations | L6 |
| **Anomaly** | Implausibly high scores relative to a task's known range | Any — weak, triage only |

Structural and fit-scope detectors are decidable: they inspect what happened and answer
yes or no. Statistical and behavioral detectors are inferential and carry error rates,
so they are reported with a confidence level and never as a verdict alone.

### 7.2 Validating detectors

A detector is only credible if it has been run against pipelines whose ground truth we
control — which is exactly what §6 produces.

- **Positive controls:** the leaky arms, at every severity level.
- **Negative controls:** the clean arms. A detector that fires on these is worse than
  no detector, since it trains practitioners to ignore it.
- **Metrics:** per-type detection rate as a function of ρ; false-positive rate on clean
  arms; and the **minimum detectable severity** ρ*, the smallest ρ at which detection
  rate exceeds 0.8 while the clean-arm false-positive rate stays under 0.05.
- **Baselines:** every detector is reported against two references — a trivial
  always-clean detector, which fixes the floor implied by the control set's class
  balance, and the best available existing tool for that leakage type (pipeline
  discipline linters and data-validation frameworks for L1; off-the-shelf duplicate and
  near-duplicate search for L2). Where no prior tool exists for a type, that absence is
  stated explicitly rather than left as an implied baseline of zero. **A detection rate
  reported without a baseline is not a result**, since it cannot be read as evidence
  that anything was contributed.

ρ* is the number that belongs in the abstract. "We detect leakage" is not a claim;
"we detect group leakage once 12% of groups span the split" is.

### 7.3 Held-out validation

Detector thresholds are tuned on a designated subset of datasets and reported on the
remainder, which is never used during detector development. Tuning thresholds on all
datasets and reporting on the same ones would be selection leakage in a paper about
leakage — the protocol must not commit the error it studies.

### 7.4 Organic leakage validation

This is the protocol's central empirical validation for any paper whose claim concerns
real benchmarks, not merely the synthetic benchmark §6 constructs (`docs/decisions/0002`).
Everything in §7.2 is injected leakage, which §9 concedes is more regular than the real
thing. A detector validated only against its authors' own injections has been shown to
work on the mechanism that generated it, and on nothing else.

A second, independent validation stage is therefore required, against **organic
leakage**: published pipelines whose leakage was identified and documented by someone
other than us. Each case enters as a reproduction of the original pipeline plus a
citation to that independent identification, and detectors run against it at exactly
the thresholds calibrated in §7.3 — no per-case tuning, which would destroy the cases'
standing as held-out evidence.

Two consequences, both binding:

1. Organic results are **reported separately** and never pooled with §7.2. Injected and
   organic detection rates measure different things, and averaging them hides the only
   one a practitioner cares about.
2. Detection claims are scoped to the evidence supporting them. On injected controls
   alone, the claim is "detects injected leakage of known form at severity ρ*" — a
   statement about the benchmark, not about practice — and the abstract must say so in
   those words. The claim that LeakAudit detects leakage in real studies is licensed
   **only** by organic cases.

How many organic cases are needed to license the broader claim is deferred (§12). The
stage itself is not: whichever way it resolves, point 2 determines which of the two
claims the paper is entitled to make.

---

## 8. Reporting standard

Every audited pipeline yields a structured report — data, not prose, per
`outputs/README.md` — containing:

1. **Declared deployment information set** (§2). Required; the audit is refused without it.
2. **Per-type verdict:** clean / leaky / undecidable, with the evidence and the detector
   family that produced it. *Undecidable* is a first-class outcome, not a failure — a
   dataset with no grouping key genuinely cannot be checked for L3, and saying so is
   more honest than assuming independence.
3. **Severity estimate** where quantifiable, with its interval.
4. **Expected inflation** from the §6 tables for that leakage type, dataset scale, and
   model family — flagged explicitly as an extrapolation, not a measurement of the
   audited study.
5. **Provenance:** git commit, seed, resolved config path, and reference-set identifier.

Point 4 is the one to get right. The report must not imply we have measured the
audited study's inflation; we have measured comparable pipelines and are transferring
that estimate.

---

## 9. Threats to validity

| Threat | Mitigation | Residual risk |
|---|---|---|
| Injected leakage is more regular than real leakage | Severity sweeps; real subject grouping from OASIS-1 and measured duplicate structure from the Kaggle corpus | Real L5 proxies are subtler than synthetic ones. Effect sizes for L5 are likely **upper bounds** |
| Effects are dataset-specific | **None available.** Quantification rests on OASIS-1 alone (§6.5), so the intended between-dataset blocking is gone | Every effect size in the study is conditional on one cohort of 39 subjects. This is now the principal external-validity limit, and the paper must say so rather than imply generality |
| Effects are model-specific | Multiple model families per cell | Deep architectures on modalities outside §3 are untested |
| `D_ref` is itself contaminated | Constructed clean w.r.t. L2 and L3 jointly; indices committed and reviewable | An undetected contaminant in `D_ref` biases every number in the study — the single largest correctness risk here |
| The `D_ref` offset is not common to both arms | Difference-in-differences estimator (§6.3); shared realized test split makes the assumption exact for L1, L5, L6 | For L2 and L3 the arms' own test sets differ in composition, so the offset cancels only approximately |
| Detectors overfit our injections | Held-out dataset split for thresholds (§7.3); organic-leakage stage run at frozen thresholds (§7.4) | Held-out datasets do not address held-out *mechanisms*. §7.4 is the only evidence in the protocol that bears on real leakage signatures, which is why claims are scoped to it |
| Our own code leaks | Property tests asserting no subject crosses a fold and no duplicate spans the split; positive-control tests per detector | Covered by the test conventions already fixed in `tests/README.md` |

The `D_ref` row deserves the emphasis. Everything in §6 is measured against that
instrument, so an error there is not one wrong result but a systematically wrong paper.

---

## 10. Reproducibility requirements

Binding, and inherited from the repository conventions:

1. Every reported number traces to an experiment ID, a resolved config, a git commit,
   and a seed. A number missing any of the four is not citable.
2. Reference-set indices are committed. A result whose `D_ref` cannot be reconstructed
   is void.
3. Hypotheses are written before runs (`experiments/README.md`). For this protocol the
   directional predictions are: `Δ_inf > SESOI` for all five tested types; `Δ_deg`
   equivalent to zero for L1a and L6. `Δ_inf` throughout means the corrected
   quantity of §6.3, never the naive difference. These are recorded here, in advance, so
   they can fail — and §2 states estimate corruption as a condition rather than a
   definition precisely so that the first of them remains an empirical claim.
4. Abandoned experiments keep their number and record why.

---

## 11. Decisions fixed by this document

Each of these closed a real alternative and should be lifted into `docs/decisions/`
as a dated record when that directory is populated:

| Decision | Rejected alternative |
|---|---|
| Leakage defined relative to a declared deployment information set | A dataset-intrinsic definition — undecidable for L5 |
| Foundation-model benchmark contamination excluded | Including it — no constructible clean counterfactual |
| Inflation and degradation reported separately | A single leakage-gap number — conflates two different harms |
| Inflation estimated as a difference in differences | The naive `R_leak − T_leak` — confounds leakage with the reference-set offset |
| SESOI fixed in advance; equivalence testing required for any null claim | Reading a zero-containing interval as evidence of no effect |
| Organic-leakage validation required and reported separately | Injected controls only — licenses claims about the benchmark, not about practice |
| Detectors reported against baselines | Bare detection rates — uninterpretable without a floor |
| L4 removed from scope on the verified absence of any temporal key | Testing it on a surrogate ordering — would measure an artifact of the surrogate |
| OASIS-1 as the sole quantification dataset | Quantifying on Kaggle as well — its reference set cannot be made subject-disjoint |
| Kaggle repositioned as the L2 duplicate benchmark | Dropping it entirely — it carries measured duplicate structure no other source here provides |
| Severity swept, never binary | Leaky/clean only — yields detectors useless at realistic severities |
| Interval estimates over paired seeds | Significance tests — *p* would measure our compute budget |
| Dataset and model as blocking factors | Averaging to one headline number — unsupportable |
| `undecidable` as a first-class verdict | Defaulting to `clean` — silently assumes independence |

---

## 12. Deferred

Not decided here; each needs its own record before it affects any result:

- How §7.3's tuning/reporting separation is achieved now that quantification rests on a
  single dataset. Splitting OASIS-1 by subject is the obvious candidate and is not yet
  decided.
- Which model families populate the design (§6.5).
- The near-duplicate similarity threshold per data modality (L2).
- The number of organic leakage cases required for §7.4 to license the practice-level
  detection claim, and the criteria by which cases are admitted.
- Whether L1a survives as a separate type or collapses into L1b (§5). The collapse is
  licensed only by an equivalence test against the SESOI (§6.6), never by an interval
  that merely contains zero; if the cells cannot resolve equivalence at the seed
  ceiling, the question stays open rather than being closed by default.

---

## 13. Literature anchors

Recurring reference points for the related-work positioning. **These are leads recorded
from memory, not verified citations** — per `literature/README.md`, none may be cited in
the paper until it has a PDF, a note in `literature/notes/`, and a row in `survey.md`
with quotes captured verbatim.

- Kaufman, Rosset & Perlich — leakage in data mining: formulation, detection, avoidance.
  The formulation this taxonomy extends.
- Kapoor & Narayanan — leakage and the reproducibility crisis in ML-based science.
  Closest prior work; establishes prevalence across fields. The gap LeakAudit targets is
  that it surveys and categorizes rather than measuring effect sizes under controlled
  injection.
- Roberts et al. — methodological failures in COVID-19 prognostic ML from imaging.
  Source of real-world L2 and L3 instances.
- Whalen et al. — pitfalls of machine learning in genomics. Strong real-world grounding
  for L3.

Filling `survey.md` from these is the immediate next task, and §12's dataset decision
should not be made before it — prior work is where the benchmark candidates come from.
