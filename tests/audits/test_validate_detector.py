import pandas as pd

from leakaudit.audits.validate_detector import run_detector_validation


def _registry_with_groups(n_groups, group_size, group_type):
    rows = []
    for g in range(n_groups):
        for m in range(group_size):
            rows.append({"image_uid": f"g{g}_m{m}", "group_id": f"g{g}", "group_type": group_type})
    return pd.DataFrame(rows)


def _all_singleton_registry(n, group_type):
    return pd.DataFrame(
        {
            "image_uid": [f"u{i}" for i in range(n)],
            "group_id": [f"u{i}" for i in range(n)],
            "group_type": group_type,
        }
    )


def test_detection_rate_is_high_when_real_group_structure_exists():
    # Many multi-member groups -> a random split is overwhelmingly likely to
    # split at least one of them, across many seeds.
    registry = _registry_with_groups(n_groups=50, group_size=4, group_type="subject")

    report = run_detector_validation(
        registry, "synthetic", "L3", seeds=list(range(10)), test_fraction=0.2
    )

    assert report.detection_rate == 1.0


def test_false_positive_rate_is_zero_for_the_grouped_control():
    # The grouped split cannot violate the entity it was built to respect,
    # by construction -- this must hold empirically across every seed too.
    registry = _registry_with_groups(n_groups=50, group_size=4, group_type="subject")

    report = run_detector_validation(
        registry, "synthetic", "L3", seeds=list(range(10)), test_fraction=0.2
    )

    assert report.false_positive_rate == 0.0


def test_detection_rate_is_zero_when_no_group_structure_exists():
    # All-singleton groups: no group can ever be split, so even the "leaky"
    # random-split arm can never trigger a finding. Detection rate reflects
    # genuine capability, not a tautology -- it must be able to read as zero.
    registry = _all_singleton_registry(n=200, group_type="content_duplicate")

    report = run_detector_validation(
        registry, "synthetic", "L2", seeds=list(range(10)), test_fraction=0.2
    )

    assert report.detection_rate == 0.0
    assert report.false_positive_rate == 0.0


def test_mismatched_leakage_type_yields_all_undecidable_and_no_rates():
    registry = _registry_with_groups(n_groups=20, group_size=4, group_type="content_duplicate")

    report = run_detector_validation(
        registry, "synthetic", "L3", seeds=list(range(5)), test_fraction=0.2
    )

    assert report.detection_rate is None
    assert report.false_positive_rate is None
    assert report.n_undecidable == 2 * 5


def test_trials_dataframe_has_one_row_per_seed_per_arm():
    registry = _registry_with_groups(n_groups=10, group_size=3, group_type="subject")

    report = run_detector_validation(
        registry, "synthetic", "L3", seeds=list(range(7)), test_fraction=0.2
    )

    assert len(report.trials) == 2 * 7
    assert set(report.trials["arm"]) == {"leaky_control", "clean_control"}
