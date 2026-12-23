"""Equivalence testing against a smallest effect size of interest (SESOI).

Uses a TOST-style rule on the 90% interval of a delta, with three outcomes
rather than significant / not significant:

- `equivalent_to_zero`: the 90% CI lies within ±SESOI. This can hold even when
  the CI excludes zero, since a precisely measured tiny effect is still
  negligible.
- `detectably_nonzero`: the 90% CI lies entirely beyond +SESOI or -SESOI.
- `undecided`: the CI crosses a SESOI boundary. The data cannot decide; the
  remedy is more seeds, which is the caller's decision.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from leakaudit.evaluation.bootstrap import ConfidenceInterval, bca_confidence_interval

SESOI_AUROC = 0.01  # default for AUROC; override for other metrics

_EQUIVALENCE_CONFIDENCE_LEVEL = 0.90


@dataclass(frozen=True)
class EquivalenceResult:
    outcome: str  # "equivalent_to_zero" | "detectably_nonzero" | "undecided"
    sesoi: float
    interval: ConfidenceInterval


def evaluate_equivalence(values: np.ndarray, sesoi: float, seed: int) -> EquivalenceResult:
    if sesoi <= 0:
        raise ValueError(f"sesoi must be positive, got {sesoi}")

    interval = bca_confidence_interval(values, _EQUIVALENCE_CONFIDENCE_LEVEL, seed)

    if -sesoi <= interval.lower and interval.upper <= sesoi:
        outcome = "equivalent_to_zero"
    elif interval.lower > sesoi or interval.upper < -sesoi:
        outcome = "detectably_nonzero"
    else:
        outcome = "undecided"

    return EquivalenceResult(outcome=outcome, sesoi=sesoi, interval=interval)
