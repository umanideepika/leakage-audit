import numpy as np
import pytest

from leakaudit.evaluation.bootstrap import bca_confidence_interval


def test_ci_contains_the_point_estimate():
    rng = np.random.default_rng(0)
    values = rng.normal(0.05, 0.01, size=20)

    ci = bca_confidence_interval(values, confidence_level=0.95, seed=0)

    assert ci.lower <= ci.point_estimate <= ci.upper


def test_ci_widens_with_greater_variance():
    rng = np.random.default_rng(0)
    tight = rng.normal(0.05, 0.001, size=20)
    wide = rng.normal(0.05, 0.05, size=20)

    tight_ci = bca_confidence_interval(tight, confidence_level=0.95, seed=0)
    wide_ci = bca_confidence_interval(wide, confidence_level=0.95, seed=0)

    assert (wide_ci.upper - wide_ci.lower) > (tight_ci.upper - tight_ci.lower)


def test_constant_input_gives_a_degenerate_point_interval():
    values = np.full(20, 0.03)

    ci = bca_confidence_interval(values, confidence_level=0.95, seed=0)

    assert ci.lower == ci.upper == ci.point_estimate == pytest.approx(0.03)


def test_single_value_gives_a_degenerate_point_interval_without_crashing():
    # scipy's BCa itself raises on a single observation (confirmed directly
    # against the installed scipy before relying on this branch); this
    # module must degrade to a point interval instead of propagating that.
    ci = bca_confidence_interval(np.array([0.07]), confidence_level=0.95, seed=0)

    assert ci.lower == ci.upper == ci.point_estimate == pytest.approx(0.07)


def test_deterministic_given_a_seed():
    rng = np.random.default_rng(0)
    values = rng.normal(0.05, 0.02, size=20)

    first = bca_confidence_interval(values, confidence_level=0.95, seed=42)
    second = bca_confidence_interval(values, confidence_level=0.95, seed=42)

    assert first == second


def test_raises_on_empty_array():
    with pytest.raises(ValueError, match="empty"):
        bca_confidence_interval(np.array([]), confidence_level=0.95, seed=0)


@pytest.mark.parametrize("confidence_level", [0.0, 1.0, -0.1, 1.1])
def test_raises_on_confidence_level_out_of_range(confidence_level):
    with pytest.raises(ValueError, match="confidence_level"):
        bca_confidence_interval(np.full(20, 0.05), confidence_level=confidence_level, seed=0)


def test_bca_coverage_property_via_simulation():
    """The statistically meaningful validation of the BCa implementation:
    simulate many independent 20-seed experiments drawn from a distribution
    with a KNOWN true mean, compute a 95% CI for each, and check that
    roughly 95% of them actually contain the true value. This is what
    distinguishes "the function runs and returns plausible-looking numbers"
    from "the interval has the coverage property it claims to have" -- the
    entire reason BCa bootstrap was treated as its own milestone rather than
    rushed in alongside D_ref.

    n_resamples is reduced from the library default (9999) purely for test
    runtime; coverage is a property of the bootstrap *procedure*, not of a
    specific resample count, and 999 is more than enough to distinguish a
    correct implementation from a broken one at this repetition count.
    """
    true_mean = 0.05
    n_simulations = 200
    n_seeds_per_experiment = 20
    misses = 0

    rng = np.random.default_rng(12345)
    for i in range(n_simulations):
        experiment_values = rng.normal(true_mean, 0.02, size=n_seeds_per_experiment)
        ci = bca_confidence_interval(experiment_values, confidence_level=0.95, seed=i, n_resamples=999)
        if not (ci.lower <= true_mean <= ci.upper):
            misses += 1

    coverage = 1 - (misses / n_simulations)
    # Nominal is 0.95; this loose 0.85 floor is a >4-std margin below the
    # expected miss rate at n=200 (expected misses ~10, std ~3.1), so it
    # will not flake for a correct implementation but would catch a
    # genuinely broken one (e.g. a sign error or a degenerate interval).
    assert coverage >= 0.85, f"observed coverage {coverage:.3f} is implausibly low for a 95% BCa interval"
