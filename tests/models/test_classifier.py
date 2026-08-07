import numpy as np
import pytest

from leakaudit.models.classifier import LinearSVMModel, LogisticRegressionModel, RandomForestModel


def _linearly_separable():
    rng = np.random.default_rng(0)
    class_a = rng.normal(loc=-3, scale=0.5, size=(50, 2))
    class_b = rng.normal(loc=3, scale=0.5, size=(50, 2))
    features = np.vstack([class_a, class_b])
    labels = np.array([0] * 50 + [1] * 50)
    return features, labels


def test_fits_and_predicts_correctly_on_trivially_separable_data():
    features, labels = _linearly_separable()
    model = LogisticRegressionModel(seed=0).fit(features, labels)

    predictions = model.predict(features)

    assert (predictions == labels).mean() > 0.98


def test_classes_are_recorded_after_fit():
    features, labels = _linearly_separable()
    model = LogisticRegressionModel(seed=0).fit(features, labels)

    assert set(model.classes_.tolist()) == {0, 1}


def test_predict_proba_columns_align_with_classes_and_sum_to_one():
    features, labels = _linearly_separable()
    model = LogisticRegressionModel(seed=0).fit(features, labels)

    proba = model.predict_proba(features)

    assert proba.shape == (len(features), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_predict_before_fit_raises():
    model = LogisticRegressionModel(seed=0)
    with pytest.raises(RuntimeError, match="before fit"):
        model.predict(np.zeros((2, 2)))


def test_predict_proba_before_fit_raises():
    model = LogisticRegressionModel(seed=0)
    with pytest.raises(RuntimeError, match="before fit"):
        model.predict_proba(np.zeros((2, 2)))


def test_same_seed_gives_identical_fitted_coefficients():
    features, labels = _linearly_separable()
    a = LogisticRegressionModel(seed=7).fit(features, labels)
    b = LogisticRegressionModel(seed=7).fit(features, labels)

    assert np.allclose(a._model.coef_, b._model.coef_)


@pytest.mark.parametrize("model_cls", [LinearSVMModel, RandomForestModel])
class TestOtherModelFamiliesShareLogisticRegressionsContract:
    """Both new model families must satisfy the exact same
    fit/predict/predict_proba/classes_ contract `models.pipeline` already
    relies on for `LogisticRegressionModel` -- that contract, not any one
    family's internals, is what the rest of the pipeline is written against.
    """

    def test_fits_and_predicts_correctly_on_trivially_separable_data(self, model_cls):
        features, labels = _linearly_separable()
        model = model_cls(seed=0).fit(features, labels)

        predictions = model.predict(features)

        assert (predictions == labels).mean() > 0.98

    def test_classes_are_recorded_after_fit(self, model_cls):
        features, labels = _linearly_separable()
        model = model_cls(seed=0).fit(features, labels)

        assert set(model.classes_.tolist()) == {0, 1}

    def test_predict_proba_columns_align_with_classes_and_sum_to_one(self, model_cls):
        features, labels = _linearly_separable()
        model = model_cls(seed=0).fit(features, labels)

        proba = model.predict_proba(features)

        assert proba.shape == (len(features), 2)
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_predict_before_fit_raises(self, model_cls):
        model = model_cls(seed=0)
        with pytest.raises(RuntimeError, match="before fit"):
            model.predict(np.zeros((2, 2)))

    def test_predict_proba_before_fit_raises(self, model_cls):
        model = model_cls(seed=0)
        with pytest.raises(RuntimeError, match="before fit"):
            model.predict_proba(np.zeros((2, 2)))

    def test_same_seed_gives_identical_predictions(self, model_cls):
        features, labels = _linearly_separable()
        a = model_cls(seed=7).fit(features, labels)
        b = model_cls(seed=7).fit(features, labels)

        assert np.array_equal(a.predict(features), b.predict(features))
