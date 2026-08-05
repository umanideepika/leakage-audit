# Experiments

One directory per experiment. An experiment is a question with a fixed protocol,
not a single script run.

## Naming

```
NNN-short-slug/          e.g. 001-baseline-random-split
                              002-subject-wise-split
                              003-preprocessing-before-split
```

Numbers are assigned in order and never reused, even if an experiment is abandoned
(abandoned ones keep their number and record why they were dropped).

## Contents of an experiment directory

| File | Purpose |
|------|---------|
| `README.md` | Hypothesis, protocol, and — after the run — the conclusion |
| `config.yaml` | The exact configuration used, or an override of a base config in `configs/` |
| `run.sh` | The literal command(s) executed, so the run is repeatable verbatim |
| `RESULTS.md` | Headline numbers plus pointers into `outputs/` and `logs/` |

Generated artifacts do **not** live here. They go to `outputs/<experiment-id>/`
and `logs/<experiment-id>/`, referenced by path.

## Experiment README template

```markdown
# NNN — <title>

## Hypothesis
What we expect to observe, stated so it could be wrong.

## Protocol
Data, splits, model, metrics, seeds, number of repetitions.

## Controls
What is held fixed relative to the experiment it is compared against.

## Status
planned | running | complete | abandoned

## Conclusion
Filled in after the run. State what the result supports — and what it does not.
```

## Rules

- Write the hypothesis **before** running anything. A conclusion written after
  seeing the numbers is a description, not a finding.
- Change one thing at a time relative to the baseline, and name that thing in the slug.
- Record the git commit hash and random seed in `RESULTS.md`. A result without both
  is not citable in the paper.
