"""The "Anomaly" detector family (methodology §7.1): "implausibly high
scores relative to a task's known range ... weak, triage only." No
structural understanding of subjects or duplicates at all — fits a model on
the train fold and flags "leaky" if its own reported score exceeds a fixed
threshold, exactly the informal "my accuracy looks suspiciously high"
heuristic a practitioner might apply without any subject-aware splitting.

Needs a feature table and a fitted-model recipe beyond what
`run_detector_validation`'s `(registry, split, leakage_type)` call shape
carries, so this is a factory: `make_anomaly_threshold_detector(...)` closes
over that extra context and returns a detector function with the same call
shape as `audit_structural_split`, reusing M5's `fit_and_score` internally
rather than a second fit/score implementation.
"""

from __future__ import annotations

from typing import Callable

import pandas as pd

from leakaudit.audits.structural import StructuralAuditResult
from leakaudit.models.pipeline import fit_and_score

# Fixed rather than seeded per trial: only the split varies across trials in
# this comparison (matching M6's convention — `lbfgs`'s random_state has
# negligible effect on this problem's converged solution; see M5/M6 notes).
_MODEL_SEED = 0


def make_anomaly_threshold_detector(
    feature_table: pd.DataFrame,
    transform_factory: Callable,
    model_factory: Callable,
    record_id_col: str,
    label_col: str,
    metric: str,
    threshold: float,
    positive_label=None,
) -> Callable:
    def _detect(registry: pd.DataFrame, split: pd.Series, leakage_type: str) -> StructuralAuditResult:
        train_ids = set(split.index[split == "train"])
        test_ids = set(split.index[split == "test"])
        train_data = feature_table.loc[feature_table[record_id_col].isin(train_ids)]
        test_data = feature_table.loc[feature_table[record_id_col].isin(test_ids)]

        try:
            score = fit_and_score(
                transform_factory(),
                model_factory,
                train_data,
                test_data,
                record_id_col,
                label_col,
                metric,
                positive_label,
            )
        except ValueError:
            # e.g. a single-class test fold on this small cohort -- the
            # score itself is undefined, so no anomaly judgment can be made.
            return StructuralAuditResult(leakage_type, "undecidable", len(registry), 0, 0, 0, ())

        verdict = "leaky" if score > threshold else "clean"
        return StructuralAuditResult(leakage_type, verdict, len(registry), 0, 0, 0, ())

    return _detect
