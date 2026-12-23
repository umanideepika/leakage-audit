"""Anomaly-threshold baseline: fit a model on the train fold and call the
split "leaky" if its test score exceeds a fixed threshold. This is the
informal "accuracy looks too high" check, with no knowledge of subjects or
duplicates.

It needs a feature table and model recipe beyond the standard detector
signature, so `make_anomaly_threshold_detector` closes over them and returns
a function with the same signature as `audit_structural_split`.
"""

from __future__ import annotations

from typing import Callable

import pandas as pd

from leakaudit.audits.structural import StructuralAuditResult
from leakaudit.models.pipeline import fit_and_score

# Fixed across trials so only the split varies. lbfgs converges to
# essentially the same solution regardless of random_state here.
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
            # e.g. a single-class test fold: the score is undefined.
            return StructuralAuditResult(leakage_type, "undecidable", len(registry), 0, 0, 0, ())

        verdict = "leaky" if score > threshold else "clean"
        return StructuralAuditResult(leakage_type, verdict, len(registry), 0, 0, 0, ())

    return _detect
