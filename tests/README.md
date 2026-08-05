# Tests

Automated tests for `src/leakaudit/`. The directory layout mirrors the package,
so `tests/splits/test_grouped.py` tests `leakaudit/splits/grouped.py`.

## Categories

| Kind | Purpose |
|------|---------|
| **Unit** | Individual functions, with small synthetic inputs |
| **Property** | Invariants that must hold for all inputs — e.g. no identifier appears in two folds |
| **Regression** | Known-answer tests pinning outputs that previously broke |
| **Smoke** | An end-to-end run on a tiny fixture, to catch pipeline wiring errors |

## What matters most here

This project's claims are about leakage, so the test suite must be able to *catch
leakage in our own code*:

- Splits: no group, subject, or time index crosses a fold boundary.
- Transforms: fitting on a training fold and applying to a test fold produces the
  same result as fitting on that fold in isolation — statistics never leak backwards.
- Determinism: identical seed and config produce identical metrics.
- Deliberately leaky fixtures are detected by the audits that are supposed to
  detect them. A leakage detector with no positive-control test is unverified.

## Rules

1. Tests use synthetic fixtures only. Never a path into `data/`, and never the network.
2. Tests are fast enough to run on every commit; anything slow is marked and run separately.
3. A bug fix ships with the test that would have caught it.
