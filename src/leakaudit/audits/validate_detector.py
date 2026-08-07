"""Detector validation per methodology §7.2: run a detector against positive
controls (the naive random split — the leaky arm, since it ignores entity
structure) and negative controls (the grouped split — the clean arm, which
cannot violate the entity it was built to respect), and report the empirical
detection rate and false-positive rate.

This validates the two natural endpoints, fully-random vs fully-grouped. The
graduated severity sweep (methodology §6.4's dose-response, and the
minimum-detectable-severity ρ* of §7.2) needs the injection harness from §6 —
`P_clean`/`P_leak` arms with a continuous severity knob — which does not
exist yet; that is quantification, not detection, and is out of scope here.

`detector_fn` defaults to `audit_structural_split` (LeakAudit's own detector)
so every existing caller is unaffected, but accepts any callable with the
same `(registry, split, leakage_type) -> result-with-a-.verdict` shape —
this is the hook `baselines/` uses to run trivial and heuristic baseline
detectors through this exact same harness, rather than a second one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from leakaudit.audits.structural import audit_structural_split
from leakaudit.splits.strategies import grouped_split, random_split


@dataclass(frozen=True)
class DetectorValidationReport:
    dataset_name: str
    leakage_type: str
    n_seeds: int
    detection_rate: float | None  # None when every trial was undecidable
    false_positive_rate: float | None
    n_undecidable: int
    trials: pd.DataFrame


def run_detector_validation(
    registry: pd.DataFrame,
    dataset_name: str,
    leakage_type: str,
    seeds: list[int],
    test_fraction: float = 0.2,
    detector_fn: Callable = audit_structural_split,
) -> DetectorValidationReport:
    image_uids = registry["image_uid"].tolist()
    rows = []
    for seed in seeds:
        leaky_split = random_split(image_uids, seed=seed, test_fraction=test_fraction)
        clean_split = grouped_split(registry, seed=seed, test_fraction=test_fraction)

        leaky_result = detector_fn(registry, leaky_split, leakage_type)
        clean_result = detector_fn(registry, clean_split, leakage_type)

        rows.append(
            {
                "seed": seed,
                "arm": "leaky_control",
                "verdict": leaky_result.verdict,
                "n_violating_groups": leaky_result.n_violating_groups,
            }
        )
        rows.append(
            {
                "seed": seed,
                "arm": "clean_control",
                "verdict": clean_result.verdict,
                "n_violating_groups": clean_result.n_violating_groups,
            }
        )

    trials = pd.DataFrame(rows)
    n_undecidable = int((trials["verdict"] == "undecidable").sum())

    if n_undecidable == len(trials):
        detection_rate = None
        false_positive_rate = None
    else:
        leaky_rows = trials.loc[trials["arm"] == "leaky_control"]
        clean_rows = trials.loc[trials["arm"] == "clean_control"]
        detection_rate = float((leaky_rows["verdict"] == "leaky").mean())
        false_positive_rate = float((clean_rows["verdict"] == "leaky").mean())

    return DetectorValidationReport(
        dataset_name=dataset_name,
        leakage_type=leakage_type,
        n_seeds=len(seeds),
        detection_rate=detection_rate,
        false_positive_rate=false_positive_rate,
        n_undecidable=n_undecidable,
        trials=trials,
    )
