import numpy as np
import pytest

from leakaudit.evaluation.equivalence import SESOI_AUROC, evaluate_equivalence


def test_tight_interval_within_sesoi_is_equivalent_to_zero():
    rng = np.random.default_rng(0)
    # a true effect of 0.001, far inside the SESOI of 0.01, measured tightly
    values = rng.normal(0.001, 0.0005, size=20)

    result = evaluate_equivalence(values, sesoi=SESOI_AUROC, seed=0)

    assert result.outcome == "equivalent_to_zero"


def test_precisely_measured_tiny_nonzero_effect_is_still_equivalent_to_zero():
    # The point of testing equivalence rather than significance: a CI that
    # excludes zero but sits entirely within +/-SESOI is still negligible
    # for decision purposes.
    rng = np.random.default_rng(0)
    values = rng.normal(0.003, 0.0002, size=20)  # excludes zero, still << SESOI

    result = evaluate_equivalence(values, sesoi=SESOI_AUROC, seed=0)

    assert result.interval.lower > 0  # confirms the CI does exclude zero
    assert result.outcome == "equivalent_to_zero"


def test_clear_large_positive_effect_is_detectably_nonzero():
    rng = np.random.default_rng(0)
    values = rng.normal(0.15, 0.01, size=20)  # far beyond SESOI

    result = evaluate_equivalence(values, sesoi=SESOI_AUROC, seed=0)

    assert result.outcome == "detectably_nonzero"


def test_clear_large_negative_effect_is_detectably_nonzero():
    rng = np.random.default_rng(0)
    values = rng.normal(-0.15, 0.01, size=20)

    result = evaluate_equivalence(values, sesoi=SESOI_AUROC, seed=0)

    assert result.outcome == "detectably_nonzero"


def test_imprecise_interval_straddling_the_sesoi_boundary_is_undecided():
    rng = np.random.default_rng(0)
    # wide noise around a value near the SESOI boundary -- neither fully
    # inside nor fully outside +/-SESOI
    values = rng.normal(0.01, 0.03, size=20)

    result = evaluate_equivalence(values, sesoi=SESOI_AUROC, seed=0)

    assert result.outcome == "undecided"


def test_raises_on_nonpositive_sesoi():
    with pytest.raises(ValueError, match="sesoi"):
        evaluate_equivalence(np.full(20, 0.01), sesoi=0.0, seed=0)
