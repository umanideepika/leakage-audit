"""Classification accuracy, the metric Yagis et al. 2021 report.

`score_pipeline` supports only AUROC and macro-F1, so this module calls
`fit_pipeline` and computes accuracy directly.
"""

from __future__ import annotations

import pandas as pd

from leakaudit.models.pipeline import fit_pipeline
from leakaudit.splits.strategies import grouped_split, random_split


def score_arm_accuracy(
    arm_fold: pd.Series,
    feature_table: pd.DataFrame,
    transform_factory,
    model_factory,
    record_id_col: str,
    label_col: str,
) -> float:
    """Accuracy of one arm's pipeline on its own test fold (the fold used
    for R in `experiment.arm_scoring.score_arm`).
    """
    train_ids = set(arm_fold.index[arm_fold == "train"])
    test_ids = set(arm_fold.index[arm_fold == "test"])

    train_data = feature_table.loc[feature_table[record_id_col].isin(train_ids)]
    test_data = feature_table.loc[feature_table[record_id_col].isin(test_ids)]

    fitted = fit_pipeline(transform_factory(), model_factory, train_data, record_id_col, label_col)
    features_test = fitted.transform.apply(test_data).to_numpy()
    labels_test = test_data[label_col].to_numpy()
    predictions = fitted.model.predict(features_test)
    return float((predictions == labels_test).mean())


def compare_accuracy_under_split_regimes(
    registry_working_set: pd.DataFrame,
    feature_table: pd.DataFrame,
    transform_factory,
    model_factory_by_seed,
    seeds: list,
    test_fraction: float,
    record_id_col: str,
    label_col: str,
) -> tuple:
    """Accuracy under a record-level random split (leaky) and a
    subject-grouped split (clean), as described by Yagis et al. 2021.
    No synthetic injection. Used by experiments 003 and 005.

    Returns `(clean_accuracies, leaky_accuracies)`, one value per seed.
    """
    image_uids = registry_working_set[record_id_col].tolist()
    clean_accs, leaky_accs = [], []
    for seed in seeds:
        leaky_fold = random_split(image_uids, seed=seed, test_fraction=test_fraction)
        clean_fold = grouped_split(registry_working_set, seed=seed, test_fraction=test_fraction)
        model_factory = lambda s=seed: model_factory_by_seed(s)  # noqa: E731

        leaky_accs.append(
            score_arm_accuracy(leaky_fold, feature_table, transform_factory, model_factory, record_id_col, label_col)
        )
        clean_accs.append(
            score_arm_accuracy(clean_fold, feature_table, transform_factory, model_factory, record_id_col, label_col)
        )
    return clean_accs, leaky_accs
