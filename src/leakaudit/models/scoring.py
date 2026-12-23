"""Classification metrics: AUROC (primary) and macro-F1 (secondary).

Thin wrappers over scikit-learn. No regression metrics, since neither dataset
supports a regression framing.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def compute_auroc(y_true: np.ndarray, y_pred_proba_positive: np.ndarray) -> float:
    distinct_classes = sorted(set(y_true.tolist()))
    if len(distinct_classes) < 2:
        raise ValueError(
            f"AUROC is undefined for a test set containing only one class "
            f"(got {distinct_classes}) -- this typically means the test split is "
            f"too small or too imbalanced for this metric, not that the model is perfect"
        )
    return float(roc_auc_score(y_true, y_pred_proba_positive))


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro"))
