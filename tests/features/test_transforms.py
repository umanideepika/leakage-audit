import numpy as np
import pandas as pd
import pytest

from leakaudit.features.transforms import StandardScaler


def _data(values, ids=None):
    ids = ids or [f"u{i}" for i in range(len(values))]
    return pd.DataFrame({"id": ids, "x": values})


def test_fit_records_correct_mean_and_std():
    data = _data([1.0, 2.0, 3.0, 4.0])
    scaler = StandardScaler(feature_cols=("x",)).fit(data, "id")

    assert scaler.means_["x"] == pytest.approx(2.5)
    assert scaler.stds_["x"] == pytest.approx(np.std([1.0, 2.0, 3.0, 4.0]))


def test_fit_records_the_correct_fit_scope():
    data = _data([1.0, 2.0, 3.0], ids=["a", "b", "c"])
    scaler = StandardScaler(feature_cols=("x",)).fit(data, "id")

    assert scaler.fit_scope_ == frozenset({"a", "b", "c"})


def test_apply_on_the_fit_data_gives_zero_mean_unit_variance():
    data = _data([1.0, 2.0, 3.0, 4.0])
    scaler = StandardScaler(feature_cols=("x",)).fit(data, "id")

    out = scaler.apply(data)

    assert out["x"].mean() == pytest.approx(0.0, abs=1e-9)
    assert out["x"].std(ddof=0) == pytest.approx(1.0)


def test_apply_on_different_data_uses_the_fit_statistics_not_its_own():
    train = _data([1.0, 2.0, 3.0, 4.0])
    test = _data([10.0, 20.0], ids=["t1", "t2"])
    scaler = StandardScaler(feature_cols=("x",)).fit(train, "id")

    out = scaler.apply(test)

    # standardized using TRAIN's mean/std (2.5, ~1.118), not test's own
    expected = (test["x"] - 2.5) / np.std([1.0, 2.0, 3.0, 4.0])
    assert np.allclose(out["x"], expected)


def test_apply_before_fit_raises():
    data = _data([1.0, 2.0])
    scaler = StandardScaler(feature_cols=("x",))
    with pytest.raises(RuntimeError, match="before fit"):
        scaler.apply(data)


def test_raises_on_null_record_id():
    data = pd.DataFrame({"id": ["a", None], "x": [1.0, 2.0]})
    with pytest.raises(ValueError, match="null values"):
        StandardScaler(feature_cols=("x",)).fit(data, "id")


def test_raises_on_duplicate_record_id():
    data = pd.DataFrame({"id": ["a", "a"], "x": [1.0, 2.0]})
    with pytest.raises(ValueError, match="duplicate values"):
        StandardScaler(feature_cols=("x",)).fit(data, "id")


def test_constant_column_does_not_divide_by_zero():
    data = _data([5.0, 5.0, 5.0])
    scaler = StandardScaler(feature_cols=("x",)).fit(data, "id")

    out = scaler.apply(data)

    assert scaler.stds_["x"] == pytest.approx(1.0)  # fallback, not 0
    assert (out["x"] == 0.0).all()


def test_supports_multiple_feature_columns():
    data = pd.DataFrame({"id": ["a", "b"], "x": [1.0, 3.0], "y": [10.0, 20.0]})
    scaler = StandardScaler(feature_cols=("x", "y")).fit(data, "id")
    out = scaler.apply(data)
    assert list(out.columns) == ["x", "y"]
