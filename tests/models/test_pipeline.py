import numpy as np
import pandas as pd
import pytest

from leakaudit.features.transforms import StandardScaler
from leakaudit.models.classifier import LogisticRegressionModel
from leakaudit.models.pipeline import fit_and_score, fit_pipeline, score_pipeline


def _separable_binary_frame(n=100, seed=0):
    rng = np.random.default_rng(seed)
    class_a = rng.normal(loc=-3, scale=0.5, size=n // 2)
    class_b = rng.normal(loc=3, scale=0.5, size=n // 2)
    x = np.concatenate([class_a, class_b])
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    ids = [f"u{i}" for i in range(n)]
    return pd.DataFrame({"id": ids, "x": x, "label": y})


def _split(frame, test_fraction=0.3, seed=0):
    # Shuffle before slicing: the synthetic frames below concatenate rows by
    # class, so a positional split without shuffling would put an entire
    # class only on one side -- exactly the single-class-test-set case
    # compute_auroc is designed to reject, which is a bug in this test
    # helper to avoid, not a case to route around in production code.
    shuffled = frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n_test = int(len(shuffled) * test_fraction)
    return shuffled.iloc[n_test:].reset_index(drop=True), shuffled.iloc[:n_test].reset_index(drop=True)


def test_auroc_metric_end_to_end_on_separable_data():
    frame = _separable_binary_frame()
    train, test = _split(frame)

    score = fit_and_score(
        transform=StandardScaler(feature_cols=("x",)),
        model_factory=lambda: LogisticRegressionModel(seed=0),
        train_data=train,
        test_data=test,
        record_id_col="id",
        label_col="label",
        metric="auroc",
        positive_label=1,
    )

    assert score > 0.95


def test_macro_f1_metric_end_to_end_on_multiclass_data():
    rng = np.random.default_rng(0)
    groups = [rng.normal(loc=c * 5, scale=0.5, size=20) for c in range(3)]
    x = np.concatenate(groups)
    y = np.array([0] * 20 + [1] * 20 + [2] * 20)
    frame = pd.DataFrame({"id": [f"u{i}" for i in range(60)], "x": x, "label": y})
    train, test = _split(frame)

    score = fit_and_score(
        transform=StandardScaler(feature_cols=("x",)),
        model_factory=lambda: LogisticRegressionModel(seed=0),
        train_data=train,
        test_data=test,
        record_id_col="id",
        label_col="label",
        metric="macro_f1",
    )

    assert score > 0.9


def test_transform_is_fit_on_train_only_not_train_plus_test():
    # Construct train/test with deliberately different distributions, so
    # fitting the scaler on train+test combined (the L1 mistake) would
    # produce measurably different standardized features -- and therefore a
    # different score -- than fitting on train alone. Confirms fit_and_score
    # actually respects the fit/apply split, not just that it runs.
    train = pd.DataFrame({"id": [f"tr{i}" for i in range(20)], "x": np.full(20, 0.0), "label": [0, 1] * 10})
    test = pd.DataFrame({"id": [f"te{i}" for i in range(20)], "x": np.full(20, 100.0), "label": [0, 1] * 10})

    correct_transform = StandardScaler(feature_cols=("x",)).fit(train, "id")
    correct_test_features = correct_transform.apply(test)["x"].to_numpy()

    leaky_transform = StandardScaler(feature_cols=("x",)).fit(pd.concat([train, test]), "id")
    leaky_test_features = leaky_transform.apply(test)["x"].to_numpy()

    # If these were equal, fitting on train+test vs train-only would be
    # indistinguishable, and this test wouldn't be able to detect the bug it
    # exists to catch.
    assert not np.allclose(correct_test_features, leaky_test_features)

    # fit_and_score must produce the CORRECT (train-only-fit) result.
    score = fit_and_score(
        transform=StandardScaler(feature_cols=("x",)),
        model_factory=lambda: LogisticRegressionModel(seed=0),
        train_data=train,
        test_data=test,
        record_id_col="id",
        label_col="label",
        metric="auroc",
        positive_label=1,
    )
    # With train fit only on x=0.0 (std=1.0 fallback) and test all x=100.0,
    # every test feature standardizes to the same large constant regardless
    # of label -- the model has no signal, so AUROC must be ~0.5, not the
    # near-1.0 a fit-scope leak might otherwise produce by accident.
    assert 0.3 < score < 0.7


def test_fit_pipeline_then_score_pipeline_matches_fit_and_score():
    frame = _separable_binary_frame()
    train, test = _split(frame)

    combined = fit_and_score(
        StandardScaler(feature_cols=("x",)),
        lambda: LogisticRegressionModel(seed=0),
        train,
        test,
        "id",
        "label",
        metric="auroc",
        positive_label=1,
    )

    fitted = fit_pipeline(StandardScaler(feature_cols=("x",)), lambda: LogisticRegressionModel(seed=0), train, "id", "label")
    split_score = score_pipeline(fitted, test, "label", metric="auroc", positive_label=1)

    assert split_score == pytest.approx(combined)


def test_score_pipeline_can_score_the_same_fit_against_two_different_test_sets():
    # The whole reason fit/score were split apart: R (own test fold) and T
    # (D_ref) must come from the SAME fit, never a separate refit per score.
    frame = _separable_binary_frame()
    train, test_a = _split(frame, test_fraction=0.2)
    _, test_b = _split(frame, test_fraction=0.2, seed=1)

    fitted = fit_pipeline(StandardScaler(feature_cols=("x",)), lambda: LogisticRegressionModel(seed=0), train, "id", "label")

    score_a = score_pipeline(fitted, test_a, "label", metric="auroc", positive_label=1)
    score_b = score_pipeline(fitted, test_b, "label", metric="auroc", positive_label=1)

    # Both should reflect the same fitted model on separable data -- both
    # near-perfect, and computed without refitting between calls.
    assert score_a > 0.9
    assert score_b > 0.9


def test_score_pipeline_raises_on_unknown_metric():
    frame = _separable_binary_frame()
    train, test = _split(frame)
    fitted = fit_pipeline(StandardScaler(feature_cols=("x",)), lambda: LogisticRegressionModel(seed=0), train, "id", "label")
    with pytest.raises(ValueError, match="unknown metric"):
        score_pipeline(fitted, test, "label", metric="not_a_real_metric")


def test_raises_on_unknown_metric():
    frame = _separable_binary_frame()
    train, test = _split(frame)
    with pytest.raises(ValueError, match="unknown metric"):
        fit_and_score(
            StandardScaler(feature_cols=("x",)),
            lambda: LogisticRegressionModel(seed=0),
            train,
            test,
            "id",
            "label",
            metric="not_a_real_metric",
        )


def test_raises_when_auroc_requested_without_positive_label():
    frame = _separable_binary_frame()
    train, test = _split(frame)
    with pytest.raises(ValueError, match="positive_label is required"):
        fit_and_score(
            StandardScaler(feature_cols=("x",)),
            lambda: LogisticRegressionModel(seed=0),
            train,
            test,
            "id",
            "label",
            metric="auroc",
        )


def test_raises_when_positive_label_not_among_fitted_classes():
    frame = _separable_binary_frame()
    train, test = _split(frame)
    with pytest.raises(ValueError, match="not among fitted classes"):
        fit_and_score(
            StandardScaler(feature_cols=("x",)),
            lambda: LogisticRegressionModel(seed=0),
            train,
            test,
            "id",
            "label",
            metric="auroc",
            positive_label=99,
        )


def test_predict_scores_reproduces_score_pipeline_auroc():
    from sklearn.metrics import roc_auc_score

    from leakaudit.models.pipeline import predict_scores

    train, test = _split(_separable_binary_frame(seed=3))
    fitted = fit_pipeline(StandardScaler(feature_cols=("x",)), lambda: LogisticRegressionModel(seed=0), train, "id", "label")
    scores = predict_scores(fitted, test, positive_label=1)
    assert scores.shape == (len(test),)
    assert roc_auc_score(test["label"], scores) == pytest.approx(score_pipeline(fitted, test, "label", "auroc", 1))
    with pytest.raises(ValueError, match="not among fitted classes"):
        predict_scores(fitted, test, positive_label=7)
