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


def score_arm_with_predictions(
    arm_fold: pd.Series,
    feature_table: pd.DataFrame,
    d_ref_feature_table: pd.DataFrame,
    transform_factory,
    model_factory,
    record_id_col: str,
    label_col: str,
    group_col: str,
    positive_label,
) -> tuple:
    """Like `score_arm` (AUROC only), but also returns the per-record
    predictions behind R and T, so intervals can resample subjects
    (`evaluation.group_bootstrap`) rather than only seeds.

    Returns (R, T, predictions) where predictions has columns
    target ("R"/"T"), record_id, group_id, y_true, y_score.
    """
    from leakaudit.models.pipeline import predict_scores

    train_ids = set(arm_fold.index[arm_fold == "train"])
    test_ids = set(arm_fold.index[arm_fold == "test"])
    train_data = feature_table.loc[feature_table[record_id_col].isin(train_ids)]
    test_data = feature_table.loc[feature_table[record_id_col].isin(test_ids)]

    fitted = fit_pipeline(transform_factory(), model_factory, train_data, record_id_col, label_col)
    r = score_pipeline(fitted, test_data, label_col, "auroc", positive_label)
    t = score_pipeline(fitted, d_ref_feature_table, label_col, "auroc", positive_label)

    frames = []
    for target, data in (("R", test_data), ("T", d_ref_feature_table)):
        frames.append(
            pd.DataFrame(
                {
                    "target": target,
                    "record_id": data[record_id_col].to_numpy(),
                    "group_id": data[group_col].to_numpy(),
                    "y_true": (data[label_col].to_numpy() == positive_label).astype(int),
                    "y_score": predict_scores(fitted, data, positive_label),
                }
            )
        )
    return r, t, pd.concat(frames, ignore_index=True)
