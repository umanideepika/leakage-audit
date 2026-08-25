# LeakAudit

A framework for detecting, quantifying, and reporting data leakage in machine
learning research pipelines.

## Status

Implemented and under active writeup. The structural leakage detector (L2
duplicate contamination, L3 group leakage), the injection and quantification
pipeline, and four experiments (`002`–`005`, covering subject-wise splitting,
a reproduction of Yagis et al. 2021, a multi-model comparison, and organic
leakage validation) have all been run, with results and figures generated
into `outputs/` and `figures/`. The manuscript (`paper/sections/`) is drafted
end to end, Introduction through Appendix; it does not yet build to a PDF
(`paper/main.tex` and a build target are still to be added) and a target
venue has not been chosen. The test suite passes (291 tests).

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

```
# environment setup
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# run a single experiment (see experiments/<id>/run.sh for the exact command)
bash experiments/002-subject-wise-split/run.sh

# run the test suite
pytest
```

## Citation

> **TODO:** Add BibTeX entry once the paper is submitted.

## License

MIT — see [`LICENSE`](LICENSE).
