import pandas as pd

from leakaudit.injection.validate_injection import (
    check_rho0_self_test,
    leaky_rate_by_severity,
    run_dose_response_validation,
)


def _subject_registry(n_groups=30, group_size=4):
    rows = []
    for g in range(n_groups):
        for m in range(group_size):
            rows.append({"image_uid": f"g{g}_m{m}", "group_id": f"g{g}", "group_type": "subject"})
    return pd.DataFrame(rows)


def test_run_dose_response_validation_produces_the_expected_trial_count():
    registry = _subject_registry()
    severities = [0.0, 0.25, 0.5, 0.75, 1.0]
    seeds = list(range(5))

    report = run_dose_response_validation(registry, "synthetic", "L3", severities, seeds, test_fraction=0.2)

    assert len(report.trials) == len(severities) * len(seeds) * 2  # 2 arms per (severity, seed)


def test_self_test_passes_on_real_injection_output():
    registry = _subject_registry()
    report = run_dose_response_validation(
        registry, "synthetic", "L3", [0.0, 0.5, 1.0], list(range(10)), test_fraction=0.2
    )
    assert check_rho0_self_test(report.trials)


def test_self_test_catches_a_manufactured_violation():
    # A positive control for the CHECK function itself: feed it trial data
    # that violates the self-test, to prove it would actually fire if the
    # injection mechanism were ever broken, not just pass on well-behaved input.
    trials = pd.DataFrame(
        {
            "severity": [0.0, 0.0],
            "seed": [0, 0],
            "arm": ["clean", "leaky"],
            "verdict": ["clean", "leaky"],  # leaky arm at severity 0 should never be leaky
        }
    )
    assert not check_rho0_self_test(trials)


def test_leaky_rate_increases_with_severity_on_real_injection_output():
    registry = _subject_registry(n_groups=40, group_size=4)
    report = run_dose_response_validation(
        registry, "synthetic", "L3", [0.0, 0.5, 1.0], list(range(10)), test_fraction=0.2
    )

    rates = leaky_rate_by_severity(report.trials)
    assert rates[0.0] == 0.0
    assert rates[1.0] == 1.0
    assert rates[0.0] <= rates[0.5] <= rates[1.0]
