# Configurations

Declarative configuration, kept separate from code so that any run can be
reproduced from a committed file plus a commit hash.

## Suggested layout

```
configs/
├── default.yaml       # base values every other config inherits
├── data/              # one file per dataset: paths, schema, split policy
├── model/             # one file per model family and its hyperparameters
├── experiment/        # compositions that reference data/ + model/ files
└── sweep/             # hyperparameter search spaces
```

## Rules

1. **Configs are committed; secrets are not.** Credentials and absolute machine
   paths go in a local, git-ignored `.env` and are referenced by variable name.
2. **Compose, do not copy.** A new experiment overrides a base config rather than
   duplicating it, so a change to a shared default propagates everywhere.
3. **Configs are versioned with results.** The resolved config for each run is
   written into `outputs/<experiment-id>/config.resolved.yaml` — the file on disk
   at run time is the record, not the file on `main` today.
4. **One format.** YAML throughout; do not mix in JSON or TOML variants.
5. **Seeds are configuration, not defaults.** Every experiment config states its
   seed explicitly.
