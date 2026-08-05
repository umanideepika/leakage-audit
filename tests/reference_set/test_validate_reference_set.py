import pandas as pd

from leakaudit.data.validate import ValidationReport
from leakaudit.reference_set.construction import ReferenceSetPartition, construct_reference_set
from leakaudit.reference_set.validate_reference_set import (
    check_achieved_fraction,
    check_nonempty_partition,
    check_subject_disjointness,
    validate_reference_set,
)


def _subject_registry(n_groups=30, group_size=4):
    rows = []
    for g in range(n_groups):
        for m in range(group_size):
            rows.append({"image_uid": f"g{g}_m{m}", "group_id": f"g{g}", "group_type": "subject"})
    return pd.DataFrame(rows)


def _report():
    return ValidationReport(dataset_name="test")


def test_check_subject_disjointness_passes_on_a_real_construction():
    registry = _subject_registry()
    result = construct_reference_set(registry, "synthetic", seed=0, d_ref_fraction=0.2)
    report = _report()

    check_subject_disjointness(registry, result, report)

    assert report.ok


def test_check_subject_disjointness_fails_on_a_manufactured_violation():
    registry = _subject_registry(n_groups=5, group_size=4)
    # Hand-build a partition that splits g0's members across both sides --
    # a positive control proving the check would actually catch this.
    broken_partition = pd.Series(
        {"g0_m0": "working_set", "g0_m1": "d_ref", "g0_m2": "working_set", "g0_m3": "working_set"}
    )
    for g in range(1, 5):
        for m in range(4):
            broken_partition[f"g{g}_m{m}"] = "working_set"
    result = ReferenceSetPartition(
        dataset_name="synthetic",
        seed=0,
        d_ref_fraction_target=0.2,
        partition=broken_partition,
        n_records=20,
        n_working_set=19,
        n_d_ref=1,
        d_ref_fraction_achieved=0.05,
    )
    report = _report()

    check_subject_disjointness(registry, result, report)

    assert not report.ok


def test_check_nonempty_partition_passes_when_both_sides_populated():
    result = ReferenceSetPartition("d", 0, 0.2, pd.Series(dtype=object), 10, 8, 2, 0.2)
    report = _report()
    check_nonempty_partition(result, report)
    assert report.ok


def test_check_nonempty_partition_fails_when_d_ref_is_empty():
    result = ReferenceSetPartition("d", 0, 0.2, pd.Series(dtype=object), 10, 10, 0, 0.0)
    report = _report()
    check_nonempty_partition(result, report)
    assert not report.ok


def test_check_achieved_fraction_passes_within_tolerance():
    result = ReferenceSetPartition("d", 0, 0.2, pd.Series(dtype=object), 100, 81, 19, 0.19)
    report = _report()
    check_achieved_fraction(result, report, tolerance=0.1)
    assert report.ok


def test_check_achieved_fraction_warns_not_fails_outside_tolerance():
    result = ReferenceSetPartition("d", 0, 0.2, pd.Series(dtype=object), 100, 95, 5, 0.05)
    report = _report()
    check_achieved_fraction(result, report, tolerance=0.1)
    assert report.checks[0].status == "warn"
    assert report.ok  # a warning must not trip raise_if_failed


def test_validate_reference_set_composes_all_checks_and_passes_on_clean_input():
    registry = _subject_registry()
    result = construct_reference_set(registry, "synthetic", seed=0, d_ref_fraction=0.2)

    report = validate_reference_set(registry, result)

    assert {c.name for c in report.checks} == {
        "subject_disjointness",
        "nonempty_partition",
        "achieved_fraction",
    }
    assert report.ok
