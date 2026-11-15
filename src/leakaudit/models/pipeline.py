"""`fit_pipeline` + `score_pipeline`: the orchestration that turns a
(transform, model, metric) triple plus data into a fitted pipeline and,
separately, a score against any test set — exactly what methodology §6.3
means by "score of the [arm]'s fitted model". The transform and the model
are both fit on `train_data` only; a test set is only ever applied to, never
fit on.

Split into two steps (rather than one combined `fit_and_score`, which this
module still exposes as a thin composition of both) because M6's
quantification cells need to fit *once* per arm and then score against *two*
different test sets — the arm's own held-out fold (for `R_leak`/`R_clean`)
and `D_ref` (for `T_leak`/`T_clean`, methodology §6.3). Refitting per score
would silently violate "fit only on training data" the moment someone
mis-passed `D_ref` as a second training set instead of a second test set;
separating fit from score makes that mistake structurally harder to make.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from leakaudit.models.scoring import compute_auroc, compute_macro_f1

_VALID_METRICS = ("auroc", "macro_f1")


@dataclass(frozen=True)
class FittedPipeline:
    transform: object
    model: object


def fit_pipeline(
    transform,
    model_factory: Callable,
    train_data: pd.DataFrame,
    record_id_col: str,
    label_col: str,
) -> FittedPipeline:
    fitted_transform = transform.fit(train_data, record_id_col)
    features_train = fitted_transform.apply(train_data).to_numpy()
    labels_train = train_data[label_col].to_numpy()
    model = model_factory().fit(features_train, labels_train)
    return FittedPipeline(transform=fitted_transform, model=model)


def score_pipeline(
    fitted: FittedPipeline,
    test_data: pd.DataFrame,
    label_col: str,
    metric: str,
    positive_label=None,
) -> float:
    if metric not in _VALID_METRICS:
        raise ValueError(f"unknown metric: {metric!r} (must be one of {_VALID_METRICS})")
    if metric == "auroc" and positive_label is None:
        raise ValueError("positive_label is required for the auroc metric")

    labels_test = test_data[label_col].to_numpy()

    if metric == "auroc":
        return compute_auroc(labels_test, predict_scores(fitted, test_data, positive_label))

    predictions = fitted.model.predict(fitted.transform.apply(test_data).to_numpy())
    return compute_macro_f1(labels_test, predictions)


def predict_scores(fitted: FittedPipeline, test_data: pd.DataFrame, positive_label) -> np.ndarray:
    """Positive-class probability per record of `test_data`, in row order.

    Exposed separately from `score_pipeline` so a caller can keep per-record
    predictions (needed for subject-level bootstrap intervals,
    `evaluation.group_bootstrap`) instead of only the aggregate score.
    """
    classes = list(fitted.model.classes_)
    if positive_label not in classes:
        raise ValueError(f"positive_label {positive_label!r} not among fitted classes {classes}")
    features_test = fitted.transform.apply(test_data).to_numpy()
    return fitted.model.predict_proba(features_test)[:, classes.index(positive_label)]


def fit_and_score(
    transform,
    model_factory: Callable,
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    record_id_col: str,
    label_col: str,
    metric: str,
    positive_label=None,
) -> float:
    fitted = fit_pipeline(transform, model_factory, train_data, record_id_col, label_col)
    return score_pipeline(fitted, test_data, label_col, metric, positive_label)
