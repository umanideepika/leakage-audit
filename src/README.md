# Source Code

The installable `leakaudit` package. All reusable logic lives here; scripts and
notebooks elsewhere in the repo import from it rather than redefining behaviour.

## Planned module layout

```
leakaudit/
├── __init__.py
├── data/          # loading, validation, schema enforcement
├── identity/      # per-record group registry (subject or content identity) feeding splits/ and audits/
├── splits/        # split strategies (random, grouped, temporal) — the audit's core
├── injection/     # severity-parameterized clean/leaky arm construction (methodology §6.2)
├── reference_set/ # D_ref construction — the one-time subject-disjoint measuring instrument (§6.1)
├── features/      # feature construction, fit strictly on training folds
├── models/        # model definitions and training loops
├── audits/        # leakage detectors, one module per leakage type
├── evaluation/    # metrics, significance tests, bootstrap intervals
├── reporting/     # tables and figure generation from results
├── leakage_types.py  # shared vocabulary: which group_type each leakage type requires
└── utils/         # seeding, logging, path resolution, config loading
```

## Rules

1. **No hard-coded paths, hyperparameters, or dataset names.** They come from
   `configs/` and are passed in as arguments.
2. **No side effects at import time.** Importing a module must not read files,
   create directories, or set global state.
3. **Determinism is explicit.** Any function using randomness takes a seed or a
   generator; none reads a global RNG.
4. **Fit only on training data.** Every transform exposes a fit/apply split so
   that statistics never cross a fold boundary — this is the property the project
   exists to check, so the code must not violate it.
5. **Every public function has a test** in `tests/`, mirroring this layout.
