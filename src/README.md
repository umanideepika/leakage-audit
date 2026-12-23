# Source Code

The installable `leakaudit` package. Reusable logic lives here; scripts and
experiment runners import from it instead of redefining behaviour.

## Module layout

```
leakaudit/
├── data/                # dataset inventories, hashing, schema validation
├── identity/            # per-record group registry (subject or content identity), subject recovery for Kaggle
├── splits/              # split strategies (random, grouped, stratified grouped)
├── injection/           # clean/leaky arms with a controlled leakage severity
├── reference_set/       # D_ref: a fixed, subject-disjoint held-out set
├── features/            # feature extraction and transforms fit on training folds only
├── models/              # scikit-learn wrappers, CNN, fit/score pipeline
├── audits/              # leakage detectors
├── baselines/           # baseline detectors for comparison
├── evaluation/          # metrics, bootstrap intervals, equivalence tests
├── experiment/          # experiment runners and quantification cells
├── organic_validation/  # validation on a real, documented leakage case
├── reproductions/       # reproduction of Yagis et al. 2021
├── reporting/           # result tables and figures
├── leakage_types.py     # which registry group_type each leakage type requires
└── utils/               # path resolution and config loading
```

## Conventions

1. **No hard-coded paths, hyperparameters, or dataset names.** They come from
   `configs/` and are passed in as arguments.
2. **No side effects at import time.** Importing a module does not read files,
   create directories, or set global state.
3. **Explicit randomness.** Any function that uses randomness takes a seed or
   a generator and never reads a global RNG.
4. **Fit only on training data.** Every transform has separate fit and apply
   steps, so statistics never cross a fold boundary. This is the property the
   project audits, so the code itself must respect it.
5. **Public functions are tested** in `tests/`, which mirrors this layout.
