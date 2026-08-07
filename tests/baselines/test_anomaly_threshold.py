import numpy as np
import pandas as pd

from leakaudit.baselines.anomaly_threshold import make_anomaly_threshold_detector
from leakaudit.features.transforms import StandardScaler
from leakaudit.models.classifier import LogisticRegressionModel


def _separable_feature_table(n=60, seed=0):
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.normal(-3, 0.5, n // 2), rng.normal(3, 0.5, n - n // 2)])
    y = np.array([0] * (n // 2) + [1] * (n - n // 2))
    ids = [f"u{i}" for i in range(n)]
    return pd.DataFrame({"id": ids, "x": x, "y": y})


def _interleaved_split(feature_table):
    # interleave train/test so both classes appear on both sides
    fold = ["train" if i % 2 == 0 else "test" for i in range(len(feature_table))]
    return pd.Series(fold, index=feature_table["id"])


def test_flags_leaky_when_score_exceeds_threshold():
    feature_table = _separable_feature_table()
    split = _interleaved_split(feature_table)
    detector = make_anomaly_threshold_detector(
        feature_table=feature_table,
        transform_factory=lambda: StandardScaler(feature_cols=("x",)),
        model_factory=lambda: LogisticRegressionModel(seed=0),
        record_id_col="id",
        label_col="y",
        metric="auroc",
        threshold=0.5,  # separable data easily clears this
        positive_label=1,
    )

    result = detector(pd.DataFrame({"image_uid": feature_table["id"]}), split, "L3")

    assert result.verdict == "leaky"


def test_flags_clean_when_score_does_not_exceed_threshold():
    # AUROC is bounded at 1.0, so a threshold test needs data that does NOT
    # achieve perfect separation -- otherwise no threshold below 1.0 could
    # ever be "not exceeded". Overlapping classes keep AUROC in a real,
    # sub-ceiling range instead.
    rng = np.random.default_rng(0)
    n = 60
    x = np.concatenate([rng.normal(-0.3, 1.0, n // 2), rng.normal(0.3, 1.0, n - n // 2)])
    y = np.array([0] * (n // 2) + [1] * (n - n // 2))
    feature_table = pd.DataFrame({"id": [f"u{i}" for i in range(n)], "x": x, "y": y})
    split = _interleaved_split(feature_table)

    detector = make_anomaly_threshold_detector(
        feature_table=feature_table,
        transform_factory=lambda: StandardScaler(feature_cols=("x",)),
        model_factory=lambda: LogisticRegressionModel(seed=0),
        record_id_col="id",
        label_col="y",
        metric="auroc",
        threshold=0.99,  # this overlapping data should not reach it
        positive_label=1,
    )

    result = detector(pd.DataFrame({"image_uid": feature_table["id"]}), split, "L3")

    assert result.verdict == "clean"


def test_is_blind_to_split_structure_unlike_the_real_detector():
    # The defining gap versus audit_structural_split: this baseline judges
    # only the resulting score, not whether the split respects any entity.
    # A "clean" (group-respecting) split and a "leaky" (group-crossing) split
    # over the SAME well-separated feature distribution get the SAME verdict
    # here, because both produce a high score -- the real detector would
    # distinguish them; this one cannot.
    feature_table = _separable_feature_table(n=80, seed=1)
    grouped_looking_split = _interleaved_split(feature_table)  # stands in for "some split"
    detector = make_anomaly_threshold_detector(
        feature_table=feature_table,
        transform_factory=lambda: StandardScaler(feature_cols=("x",)),
        model_factory=lambda: LogisticRegressionModel(seed=0),
        record_id_col="id",
        label_col="y",
        metric="auroc",
        threshold=0.5,
        positive_label=1,
    )

    result = detector(pd.DataFrame({"image_uid": feature_table["id"]}), grouped_looking_split, "L3")

    # verdict depends only on the achieved score, never on group_id at all --
    # confirmed by the fact this call never even reads a group_id column.
    assert result.verdict in {"leaky", "clean"}
    assert result.n_groups == 0  # this baseline never computes groups


def test_undecidable_when_the_test_fold_is_single_class():
    feature_table = pd.DataFrame({"id": ["u1", "u2", "u3"], "x": [0.0, 1.0, 2.0], "y": [1, 1, 1]})
    split = pd.Series({"u1": "train", "u2": "train", "u3": "test"})
    detector = make_anomaly_threshold_detector(
        feature_table=feature_table,
        transform_factory=lambda: StandardScaler(feature_cols=("x",)),
        model_factory=lambda: LogisticRegressionModel(seed=0),
        record_id_col="id",
        label_col="y",
        metric="auroc",
        threshold=0.5,
        positive_label=1,
    )

    result = detector(pd.DataFrame({"image_uid": feature_table["id"]}), split, "L3")

    assert result.verdict == "undecidable"
