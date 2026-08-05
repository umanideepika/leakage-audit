"""Equivalence testing against the SESOI (methodology §6.6): "the smallest
effect size of interest ... 0.01 AUROC, or its per-metric equivalent, fixed
before any run" — and the TOST-style decision rule that goes with it: "the
90% interval on Δ falling entirely within ±SESOI" licenses an
equivalent-to-zero claim; "an interval that merely contains zero establishes
nothing."

The outcome space is three-way, not the two-way significant/not-significant
framing methodology §6.6 explicitly rejects ("No null-hypothesis significance
tests"):

- `equivalent_to_zero` — the 90% CI sits entirely within ±SESOI. This can
  hold even when the CI also excludes zero: a very precisely measured tiny
  effect is still equivalent for decision purposes, which is the point of
  testing equivalence rather than significance.
- `detectably_nonzero` — the 90% CI sits entirely outside ±SESOI (on one
  side), a clear, decision-relevant effect regardless of its precision.
- `undecided` — neither: the interval straddles a SESOI boundary. Per
  §6.6, this is the *only* correct reading of a merely-imprecise interval;
  "seeds are increased for any cell too imprecise to decide equivalence
  either way" describes an experiment-orchestration decision (more seeds,
  more resampling) that lives outside this module -- generating more real
  per-seed scores needs an actual model-fitting pipeline, which does not
  exist yet. This function only ever reports what the *given* data can
  decide, honestly, including "not enough."
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from leakaudit.evaluation.bootstrap import ConfidenceInterval, bca_confidence_interval

SESOI_AUROC = 0.01  # methodology §6.6's stated default; override for other metrics

_EQUIVALENCE_CONFIDENCE_LEVEL = 0.90  # methodology §6.6: "the 90% interval on Δ"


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
