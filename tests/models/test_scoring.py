import numpy as np
import pytest

from leakaudit.models.scoring import compute_auroc, compute_macro_f1


def test_auroc_is_one_for_perfect_separation():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])

    assert compute_auroc(y_true, proba) == pytest.approx(1.0)


def test_auroc_is_zero_for_perfectly_inverted_ranking():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    proba = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])

    assert compute_auroc(y_true, proba) == pytest.approx(0.0)


def test_auroc_is_near_half_for_uninformative_scores():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=2000)
    proba = rng.uniform(size=2000)  # unrelated to y_true

    assert 0.45 < compute_auroc(y_true, proba) < 0.55


def test_auroc_raises_on_single_class_test_set():
    y_true = np.array([1, 1, 1])
    proba = np.array([0.5, 0.6, 0.7])

    with pytest.raises(ValueError, match="only one class"):
        compute_auroc(y_true, proba)


def test_macro_f1_is_one_for_perfect_predictions():
    y_true = np.array(["A", "B", "C", "A", "B", "C"])
    y_pred = np.array(["A", "B", "C", "A", "B", "C"])

    assert compute_macro_f1(y_true, y_pred) == pytest.approx(1.0)


def test_macro_f1_penalizes_a_never_predicted_class():
    # class "C" is never predicted, so its per-class F1 is 0, dragging the
    # macro average down even though "A"/"B" are predicted perfectly.
    y_true = np.array(["A", "A", "B", "B", "C", "C"])
    y_pred = np.array(["A", "A", "B", "B", "A", "A"])

    score = compute_macro_f1(y_true, y_pred)
    assert score < 0.7
