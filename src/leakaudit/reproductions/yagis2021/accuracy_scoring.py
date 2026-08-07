"""Raw classification accuracy, computed directly from a fitted pipeline's
predictions -- the metric Yagis et al. 2021 report (their Results section
gives accuracy, before/after correcting the split), not AUROC.
`models.pipeline.score_pipeline` only supports `{"auroc", "macro_f1"}`
(`models.pipeline._VALID_METRICS`); adding a third metric there for one
reproduction's comparison table was judged out of proportion to the change,
so this module calls `models.pipeline.fit_pipeline` (unmodified) directly
and scores accuracy itself, touching no existing module.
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
    """Accuracy of one arm's fitted pipeline on its own held-out test fold --
    the same (train, test) partition `experiment.arm_scoring.score_arm` uses
    to compute R, just scored by raw accuracy instead of AUROC/macro-F1.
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
    """Accuracy under the literal record-pooled-random-split (leaky) vs.
    whole-subject-grouped-split (clean) mechanism -- the split mechanism
    Yagis et al. 2021 describe word-for-word, reused unmodified from
    `splits.strategies.random_split`/`grouped_split` (M2). No synthetic
    severity injection (`injection.arms.construct_arms`, M3) is used here.

    Shared by `reproductions.yagis2021.run_reproduction` (003) and
    `organic_validation.run_organic_validation` (005) so the two
    experiments' accuracy figures come from one implementation, not two
    independently written copies of the same loop.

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
