"""Score computation (methodology §6.7: "AUROC primary for binary
classification, macro-F1 secondary ... for regression, RMSE ... R² secondary").
Reuses scikit-learn's metric implementations directly rather than
reimplementing them.

Only classification metrics are implemented here — neither real dataset in
this project's benchmark supports a meaningful regression framing.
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
