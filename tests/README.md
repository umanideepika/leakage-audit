# Tests

Tests for `src/leakaudit/`. The layout mirrors the package, so
`tests/splits/test_strategies.py` tests `leakaudit/splits/strategies.py`.

Run the suite from the repository root:

```
python -m pytest -q
```

## What is tested

The project measures leakage, so the tests check that the code does not leak:

- Splits: no subject or group appears on both sides of a split.
- Transforms: statistics are fit on the training fold only.
- Determinism: the same seed and config give the same metrics.
- Detectors: fixtures with known, injected leakage are flagged by the audits
  meant to find them. A detector without a positive control is not trusted.

## Conventions

1. Tests use small synthetic fixtures. They do not read from `data/` or use the
   network.
2. The suite is fast enough to run on every commit.
3. A bug fix comes with a test that would have caught it.
