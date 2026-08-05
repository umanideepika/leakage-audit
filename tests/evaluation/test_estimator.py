import numpy as np
import pytest

from leakaudit.evaluation.estimator import compute_deltas, standardized_inflation


def test_delta_inf_matches_the_hand_computed_difference_in_differences():
    r_leak = np.array([0.90, 0.92])
    r_clean = np.array([0.80, 0.81])
    t_leak = np.array([0.70, 0.71])
    t_clean = np.array([0.72, 0.73])

    deltas = compute_deltas(r_leak, r_clean, t_leak, t_clean)

    expected_inf = (r_leak - t_leak) - (r_clean - t_clean)
    assert np.allclose(deltas.inf, expected_inf)


def test_delta_deg_matches_t_clean_minus_t_leak():
    t_leak = np.array([0.70, 0.65, 0.68])
    t_clean = np.array([0.75, 0.74, 0.73])
    deltas = compute_deltas(
        r_leak=np.array([0.9, 0.9, 0.9]),
        r_clean=np.array([0.8, 0.8, 0.8]),
        t_leak=t_leak,
        t_clean=t_clean,
    )

    assert np.allclose(deltas.deg, t_clean - t_leak)


def test_delta_tot_equals_r_leak_minus_r_clean_exactly():
    # Methodology §6.3's own diagnostic: Δ_tot = Δ_inf − Δ_deg = R_leak − R_clean.
    # This must hold to floating-point precision as a direct check on the
    # whole estimator, not just on each formula in isolation.
    rng = np.random.default_rng(0)
    r_leak = rng.normal(0.9, 0.05, size=20)
    r_clean = rng.normal(0.8, 0.05, size=20)
    t_leak = rng.normal(0.7, 0.05, size=20)
    t_clean = rng.normal(0.75, 0.05, size=20)

    deltas = compute_deltas(r_leak, r_clean, t_leak, t_clean)

    assert np.allclose(deltas.tot, r_leak - r_clean)
    assert np.allclose(deltas.tot, deltas.inf - deltas.deg)


def test_zero_everywhere_when_arms_are_identical():
    # The rho=0 self-test at the estimator level: if leak and clean arms are
    # literally the same scores, every delta must be exactly zero.
    scores = np.array([0.85, 0.86, 0.84])
    deltas = compute_deltas(r_leak=scores, r_clean=scores, t_leak=scores, t_clean=scores)

    assert np.allclose(deltas.inf, 0.0)
    assert np.allclose(deltas.deg, 0.0)
    assert np.allclose(deltas.tot, 0.0)


@pytest.mark.parametrize(
    "lengths", [(3, 3, 3, 2), (3, 2, 3, 3), (1, 3, 3, 3)]
)
def test_raises_on_mismatched_lengths(lengths):
    arrays = [np.zeros(n) for n in lengths]
    with pytest.raises(ValueError, match="paired"):
        compute_deltas(*arrays)


def test_raises_on_empty_arrays():
    with pytest.raises(ValueError, match="empty"):
        compute_deltas(np.array([]), np.array([]), np.array([]), np.array([]))


def test_standardized_inflation_matches_hand_computed_value():
    delta_inf = np.array([0.05, 0.10])
    t_leak = np.array([0.5, 0.75])

    result = standardized_inflation(delta_inf, t_leak)

    assert np.allclose(result, delta_inf / (1 - t_leak))


def test_standardized_inflation_grows_large_as_t_leak_approaches_one():
    # Documents the known instability rather than hiding it: the frozen
    # methodology defines this formula as-is, and this implementation must
    # not silently clip or smooth over what it does as t_leak -> 1.
    delta_inf = np.array([0.05])
    near_one = standardized_inflation(delta_inf, np.array([0.999]))
    mid = standardized_inflation(delta_inf, np.array([0.5]))

    assert near_one[0] > mid[0] * 10
