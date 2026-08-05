"""Scores one arm's fitted pipeline against its own held-out test fold (R)
and against D_ref (T) — methodology §6.3's four quantities, computed via
*one* fit per arm by reusing `models.pipeline.fit_pipeline`/`score_pipeline`
rather than fitting twice, which would risk a caller accidentally fitting on
D_ref by mistake instead of only ever applying to it.
"""

from __future__ import annotations

import pandas as pd

from leakaudit.models.pipeline import fit_pipeline, score_pipeline


def score_arm(
    arm_fold: pd.Series,
    feature_table: pd.DataFrame,
    d_ref_feature_table: pd.DataFrame,
    transform_factory,
    model_factory,
    record_id_col: str,
    label_col: str,
    metric: str,
    positive_label=None,
) -> tuple:
    """`arm_fold`: a Series indexed by record id, values "train"/"test"
    (an `InjectedSplit.fold`, from `injection.arms.construct_arms`).
    Returns (R, T): R is the score on the arm's own test fold; T is the
    score of the *same* fitted pipeline on `d_ref_feature_table`.
    """
    train_ids = set(arm_fold.index[arm_fold == "train"])
    test_ids = set(arm_fold.index[arm_fold == "test"])

    train_data = feature_table.loc[feature_table[record_id_col].isin(train_ids)]
    test_data = feature_table.loc[feature_table[record_id_col].isin(test_ids)]

    fitted = fit_pipeline(transform_factory(), model_factory, train_data, record_id_col, label_col)
    r = score_pipeline(fitted, test_data, label_col, metric, positive_label)
    t = score_pipeline(fitted, d_ref_feature_table, label_col, metric, positive_label)
    return r, t
