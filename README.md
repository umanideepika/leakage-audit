# LeakAudit

A framework for detecting, quantifying, and reporting data leakage in machine
learning research pipelines.

Public medical-imaging benchmarks often report near-perfect accuracy. This
project asks how much of that comes from **patient leakage**: images of the
same patient landing on both sides of the train/test split. It builds a
framework for detecting, measuring and reporting that leakage, and applies it
to the widely used Kaggle Alzheimer's MRI benchmark.

![Reported vs unseen-patient accuracy across CNN settings](figures/fig18-cnn-summary.png)

## Key findings

- **The Kaggle Alzheimer's 4-class benchmark is 200 OASIS-1 patients x 32
  axial slices.** Patient identity is recovered for 79.1% of its 44,000 images
  (all 6,400 originals; labels agree with clinical CDR 6,406/6,406), so its
  leakage can be measured directly.
- **Standard random splits put 100% of test patients in the training set.**
  One public mirror ships a test set byte-identical to its training set.
- **The inflation is large.** A ResNet-18 trained on a naive split scores
  89.5% on its own test fold and 51.5% on unseen patients (majority baseline
  48.8%). The inflation (Δ_inf, subject-level 95% bootstrap CI) holds across
  architectures, corpus sizes, training recipes and task framings, and a
  decomposition shows it comes from shared patients, not duplicated images.
- **Leakage can be detected without identity labels.** A nearest-neighbour
  similarity detector flags splits with 10% or more leaked subjects and flags
  every naive split. On the Kaggle Brain Tumor MRI dataset it finds 28.3% of
  test images are near-duplicates of training images.

## Experiments

Each experiment folder has a README (hypothesis and protocol, written before
the run), `run.sh` (the literal command) and `RESULTS.md`.

| Exp. | Question | Headline |
|---|---|---|
| 002 | Subject leakage, LR on OASIS-1 clinical features | No detectable inflation |
| 003 | Reproduction of Yagis et al. 2021 slice splits | +5.5% relative accuracy |
| 004 | Model-family dependence on OASIS-1 | Only the random forest inflates |
| 005 | Organic (non-injected) Yagis case | Detected; effect undecided under seed- and subject-level CIs |
| 006 | Patient leakage in Kaggle splits, recovered ids | 100% of test patients in train; 87.5% of resolved test images have the same slice in train |
| 007 | ResNet-18, naive vs subject split | Δ_inf 0.38 [0.29, 0.48]; 93% accuracy on patient-level random labels |
| 008 | Identity-free nearest-neighbour detector | Detects >=10% leaked subjects; flags naive splits |
| 009 | Kaggle Brain Tumor MRI case study | 28.3% near-duplicate test images |
| 010 | EfficientNet-B0 version of 007 | Δ_inf 0.41 [0.35, 0.48] |
| 011 | ResNet-18 on the full 44k corpus | Δ_inf 0.47 [0.39, 0.54] |
| 012 | Copies vs patients decomposition | Patient leakage 0.465; augmented copies add ~0 |
| 013 | Stronger training recipe | Δ_inf 0.43 [0.34, 0.51] |
| 014 | Binary (demented vs not) task | Δ_inf 0.35 [0.25, 0.45] |

Design decisions and their rationale are recorded in `docs/decisions/`; the
audit methodology is in `docs/methodology.md`.

## Manuscript

A manuscript is in preparation for TMLR (`paper/tmlr/`). `make -C paper/tmlr`
regenerates every table, figure and number from `outputs/`, then compiles the
PDF. No result in the paper is typed by hand.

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
pytest   # 400 tests
```

Datasets are not redistributed. `data/MANIFEST.md` lists
the sources (OASIS-1, the Kaggle mirrors) and where to place them.

## License

MIT — see [`LICENSE`](LICENSE).
