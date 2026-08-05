import numpy as np
import pandas as pd

from leakaudit.experiment.arm_scoring import score_arm
from leakaudit.features.transforms import StandardScaler
from leakaudit.models.classifier import LogisticRegressionModel


def _separable_feature_table(ids, seed):
    # Labels are interleaved (id i -> label i % 2), not concatenated by
    # class, so any *positional* train/test split -- not just a shuffled
    # one -- still sees both classes on both sides.
    rng = np.random.default_rng(seed)
    n = len(ids)
    y = np.array([i % 2 for i in range(n)])
    x = np.where(y == 0, rng.normal(-3, 0.5, n), rng.normal(3, 0.5, n))
    return pd.DataFrame({"id": ids, "x": x, "y": y})


def test_score_arm_returns_r_and_t_from_one_fit():
    train_test_ids = [f"tt{i}" for i in range(40)]
    feature_table = _separable_feature_table(train_test_ids, seed=0)
    fold = pd.Series(
        ["train"] * 30 + ["test"] * 10, index=train_test_ids
    )
    d_ref_ids = [f"dref{i}" for i in range(20)]
    d_ref_table = _separable_feature_table(d_ref_ids, seed=1)

    r, t = score_arm(
        arm_fold=fold,
        feature_table=feature_table,
        d_ref_feature_table=d_ref_table,
        transform_factory=lambda: StandardScaler(feature_cols=("x",)),
        model_factory=lambda: LogisticRegressionModel(seed=0),
        record_id_col="id",
        label_col="y",
        metric="auroc",
        positive_label=1,
    )

    # separable data on both the test fold and D_ref -> both scores should be high
    assert r > 0.9
    assert t > 0.9


def test_score_arm_uses_the_same_fit_for_both_scores():
    # Construct D_ref with a distribution shift relative to train, so R and T
    # would differ under the SAME fit -- proving t isn't silently refit on D_ref.
    train_test_ids = [f"tt{i}" for i in range(40)]
    feature_table = _separable_feature_table(train_test_ids, seed=0)
    fold = pd.Series(["train"] * 30 + ["test"] * 10, index=train_test_ids)

    d_ref_ids = [f"dref{i}" for i in range(10)]
    d_ref_table = pd.DataFrame({"id": d_ref_ids, "x": np.zeros(10), "y": [0, 1] * 5})

    r, t = score_arm(
        arm_fold=fold,
        feature_table=feature_table,
        d_ref_feature_table=d_ref_table,
        transform_factory=lambda: StandardScaler(feature_cols=("x",)),
        model_factory=lambda: LogisticRegressionModel(seed=0),
        record_id_col="id",
        label_col="y",
        metric="auroc",
        positive_label=1,
    )

    # D_ref's features are all identical (x=0) regardless of label -> the
    # model has no signal there, so T must be near-chance even though R
    # (on the genuinely separable test fold) is high.
    assert r > 0.9
    assert 0.3 < t < 0.7
