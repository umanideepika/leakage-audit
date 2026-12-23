"""Run the structural detector and the baselines through
`run_detector_validation` with `detector_fn` swapped, so every detector sees
identical splits (same seeds, same registry).
"""

from __future__ import annotations

import pandas as pd

from leakaudit.audits.validate_detector import run_detector_validation
from leakaudit.injection.arms import construct_arms


def compare_detectors(
    dataset_name: str,
    leakage_type: str,
    registry: pd.DataFrame,
    detectors: dict,
    seeds: list,
    test_fraction: float = 0.2,
) -> pd.DataFrame:
    """Evaluate each detector on the random/grouped controls.

    `detectors` maps name to a function `(registry, split, leakage_type) ->
    StructuralAuditResult`. Returns one row per detector.
    """
    rows = []
    for detector_name, detector_fn in detectors.items():
        report = run_detector_validation(
            registry, dataset_name, leakage_type, seeds, test_fraction, detector_fn=detector_fn
        )
        rows.append(
            {
                "dataset_name": dataset_name,
                "leakage_type": leakage_type,
                "detector": detector_name,
                "n_seeds": report.n_seeds,
                "detection_rate": report.detection_rate,
                "false_positive_rate": report.false_positive_rate,
                "n_undecidable": report.n_undecidable,
            }
        )
    return pd.DataFrame(rows)


def compare_detectors_at_severities(
    dataset_name: str,
    leakage_type: str,
    registry: pd.DataFrame,
    detectors: dict,
    severities: list,
    seeds: list,
    test_fraction: float = 0.2,
) -> pd.DataFrame:
    """Like `compare_detectors`, but over a sweep of injected leakage
    severities (`construct_arms`) rather than only the two endpoints.

    On a large corpus a fully random split almost surely breaks some group, so
    a narrow detector and a complete one can both reach 100% detection at
    severity 1.0. Lower severities separate them.
    """
    rows = []
    for severity in severities:
        for detector_name, detector_fn in detectors.items():
            leaky_hits = clean_hits = n_undecidable = 0
            for seed in seeds:
                arms = construct_arms(registry, leakage_type, severity, seed, test_fraction)
                leaky_result = detector_fn(registry, arms.leaky_arm.fold, leakage_type)
                clean_result = detector_fn(registry, arms.clean_arm.fold, leakage_type)

                if leaky_result.verdict == "undecidable":
                    n_undecidable += 1
                elif leaky_result.verdict == "leaky":
                    leaky_hits += 1

                if clean_result.verdict == "undecidable":
                    n_undecidable += 1
                elif clean_result.verdict == "leaky":
                    clean_hits += 1

            rows.append(
                {
                    "dataset_name": dataset_name,
                    "leakage_type": leakage_type,
                    "detector": detector_name,
                    "severity": severity,
                    "n_seeds": len(seeds),
                    "detection_rate": leaky_hits / len(seeds),
                    "false_positive_rate": clean_hits / len(seeds),
                    "n_undecidable": n_undecidable,
                }
            )
    return pd.DataFrame(rows)
