# Configurations

Each run is defined by a committed YAML file, so a result can be reproduced
from the file plus a commit hash. Files are read with
`leakaudit.utils.config.load_yaml`.

## Layout

```
configs/
├── data/          # one file per dataset: name and data directories
└── experiment/    # one file per experiment, named <id>-<short-name>.yaml
```

Experiment configs set the dataset, leakage type, seeds, split fractions,
metric, and model settings for one experiment. The `cnn:` block holds training
hyperparameters for the CNN experiments; the `table:` block controls how the
results table for that experiment is written.

## Conventions

- Paths are relative to the repository root. Credentials and machine-specific
  paths do not go in configs.
- Every experiment config lists its seeds explicitly.
- When an experiment runs, the config it used is written to
  `outputs/<experiment-id>/config.resolved.yaml`. That copy, not the current
  file on `main`, is the record of the run.
- YAML only.
