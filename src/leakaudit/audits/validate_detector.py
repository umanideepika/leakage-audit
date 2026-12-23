"""Detector validation: run a detector on positive controls (a random split,
which ignores entity structure) and negative controls (a grouped split, which
cannot violate it), and report detection and false-positive rates.

Only the two endpoints are tested here, fully random and fully grouped; graded
leakage severity is handled by the experiment harness.

`detector_fn` defaults to `audit_structural_split` but accepts any callable
`(registry, split, leakage_type) -> result with .verdict`, so the baselines
run through the same harness.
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
