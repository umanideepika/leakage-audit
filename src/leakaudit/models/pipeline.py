"""`fit_and_score`: the orchestration that turns a (transform, model, metric)
triple plus a train/test split into one score — exactly what methodology
§6.3 means by "score of the [arm]'s fitted model". The transform and the
model are both fit on `train_data` only; `test_data` is only ever applied
to, never fit on. This function is what a future quantification run would
call once per arm to produce `R_leak`, `R_clean`, `T_leak`, or `T_clean` —
which one depends only on what `train_data`/`test_data` the caller passes in
(a leaky-arm split vs. a clean-arm split, the working-set test fold vs.
`D_ref`), not on anything this function does differently.
"""

from __future__ import annotations

from typing import Callable

import pandas as pd

from leakaudit.models.scoring import compute_auroc, compute_macro_f1

_VALID_METRICS = ("auroc", "macro_f1")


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
    if metric not in _VALID_METRICS:
        raise ValueError(f"unknown metric: {metric!r} (must be one of {_VALID_METRICS})")
    if metric == "auroc" and positive_label is None:
        raise ValueError("positive_label is required for the auroc metric")

    fitted_transform = transform.fit(train_data, record_id_col)
    features_train = fitted_transform.apply(train_data).to_numpy()
    features_test = fitted_transform.apply(test_data).to_numpy()
    labels_train = train_data[label_col].to_numpy()
    labels_test = test_data[label_col].to_numpy()

    model = model_factory().fit(features_train, labels_train)

    if metric == "auroc":
        classes = list(model.classes_)
        if positive_label not in classes:
            raise ValueError(f"positive_label {positive_label!r} not among fitted classes {classes}")
        positive_col = classes.index(positive_label)
        proba_positive = model.predict_proba(features_test)[:, positive_col]
        return compute_auroc(labels_test, proba_positive)

    predictions = model.predict(features_test)
    return compute_macro_f1(labels_test, predictions)
