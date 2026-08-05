# LeakAudit

A framework for detecting, quantifying, and reporting data leakage in machine
learning research pipelines.

## Status

Scaffolding stage — directory structure only. No implementation yet.

## Repository layout

| Path | Purpose |
|------|---------|
| `docs/` | Project documentation: design notes, methodology, protocols, decisions |
| `literature/` | Literature review — PDFs, structured notes, and the survey table |
| `data/` | Datasets, split by processing stage (`raw` → `interim` → `processed`) |
| `experiments/` | One directory per experiment: config, run script, and results pointer |
| `src/leakaudit/` | Installable source package — all reusable logic lives here |
| `configs/` | Declarative configuration files (data, model, experiment, sweeps) |
| `outputs/` | Generated results: metrics, trained models, predictions, tables |
| `figures/` | Publication-ready figures rendered from `outputs/` |
| `paper/` | Manuscript sources: sections, bibliography, camera-ready figures |
| `logs/` | Run logs, stdout captures, tracker exports |
| `tests/` | Automated tests for `src/leakaudit/` |

Each directory has its own `README.md` describing conventions for what belongs
there and what must never be committed.

## Core principles

1. **Reproducibility.** Every number in the paper traces back to a config file,
   a commit hash, and a seed. Nothing is produced by an unrecorded manual step.
2. **Separation of code and configuration.** Source code in `src/` never hard-codes
   paths, hyperparameters, or dataset names; those live in `configs/`.
3. **Immutable raw data.** `data/raw/` is read-only. All transformations write to
   `data/interim/` or `data/processed/`.
4. **Derived artifacts are disposable.** Everything in `outputs/`, `figures/`, and
   `logs/` must be regenerable from code + configs + data.

## Getting started

> **TODO:** Fill in once the environment and entry points exist.

```
# environment setup      — TODO
# run a single experiment — TODO
# run the test suite      — TODO
```

## Citation

> **TODO:** Add BibTeX entry once the paper is submitted.

## License

> **TODO:** Choose a license.
