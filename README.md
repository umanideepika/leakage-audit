# LeakAudit

A framework for detecting, quantifying, and reporting data leakage in machine
learning research pipelines.

## Status

Manuscript drafted for TMLR (`paper/tmlr/`, one-command build:
`make -C paper/tmlr`). Main result: the Kaggle Alzheimer's 4-class benchmark
is 200 OASIS-1 subjects x 32 axial slices; identities are recovered for 79.1%
of its 44,000 images, which makes its leakage measurable. The test suite
passes (393 tests).

| Exp. | Question | Headline |
|---|---|---|
| 002 | Subject leakage, LR on OASIS-1 clinical features | No detectable inflation |
| 003 | Reproduction of Yagis et al. 2021 slice splits | +5.5% relative accuracy |
| 004 | Model-family dependence on OASIS-1 | Only the random forest inflates |
| 005 | Organic (non-injected) Yagis case | Detected; effect undecided under seed- and subject-level CIs |
| 006 | Patient leakage in Kaggle splits, recovered ids | 100% of test patients in train (originals); on 44k, 87.5% of resolved test images have the same slice in train |
| 007 | ResNet-18, naive vs subject split | Inflation 0.38 accuracy; 93% on patient-level random labels |
| 008 | Identity-free nearest-neighbour detector | Detects >=10% leaked subjects; flags naive splits |
| 009 | Kaggle Brain Tumor MRI case study | 28.3% near-duplicate test images (agrees with concurrent audits) |
| 010 | EfficientNet-B0 version of 007 | Inflation 0.41 accuracy |
| 011 | ResNet-18 on the full 44k corpus | See `experiments/011-*/RESULTS.md` |

Each experiment folder has a README (hypothesis and protocol, written before
the run), `run.sh` (the literal command) and, once run, `RESULTS.md`.
Project state and decisions: `docs/KNOWLEDGE_BASE.md`, `docs/decisions/`.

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
pip install -e ".[dev,cnn]"   # exact versions: requirements-lock.txt

# run a single experiment (see experiments/<id>/run.sh for the exact command)
bash experiments/002-subject-wise-split/run.sh
# build the paper (regenerates every table, figure and number first)
make -C paper/tmlr

# run the test suite
pytest
```

## Citation

> **TODO:** Add BibTeX entry once the paper is submitted.

## License

MIT — see [`LICENSE`](LICENSE).
