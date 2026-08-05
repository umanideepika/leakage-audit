"""Validation for the D_ref partition, reusing `leakaudit.data.validate`'s
report pattern and `leakaudit.audits.structural.audit_structural_split`
directly — the same detector that finds L3 leakage in M2 is what proves the
reference set is genuinely subject-disjoint, rather than a second,
independently-maintained notion of "disjoint" that could drift from it.
"""

from __future__ import annotations

import pandas as pd

from leakaudit.audits.structural import audit_structural_split
from leakaudit.data.validate import ValidationReport
from leakaudit.reference_set.construction import ReferenceSetPartition


def check_subject_disjointness(
    registry: pd.DataFrame, result: ReferenceSetPartition, report: ValidationReport
) -> None:
    # audit_structural_split doesn't care what the two fold *labels* are --
    # only whether each group's fold values are all identical -- so
    # "working_set"/"d_ref" is checked exactly like "train"/"test" would be.
    verdict = audit_structural_split(registry, result.partition, "L3")
    if verdict.verdict == "clean":
        report.add(
            "subject_disjointness",
            "pass",
            "no subject's records appear in both the working set and D_ref",
        )
    else:
        report.add(
            "subject_disjointness",
            "fail",
            f"{verdict.n_violating_groups} subjects span the working set/D_ref boundary: "
            f"{verdict.violating_group_ids}",
        )


def check_nonempty_partition(result: ReferenceSetPartition, report: ValidationReport) -> None:
    if result.n_working_set > 0 and result.n_d_ref > 0:
        report.add(
            "nonempty_partition",
            "pass",
            f"working_set={result.n_working_set}, d_ref={result.n_d_ref}",
        )
    else:
        report.add(
            "nonempty_partition",
            "fail",
            f"a degenerate partition: working_set={result.n_working_set}, d_ref={result.n_d_ref}",
        )


def check_achieved_fraction(
    result: ReferenceSetPartition, report: ValidationReport, tolerance: float = 0.1
) -> None:
    drift = abs(result.d_ref_fraction_achieved - result.d_ref_fraction_target)
    if drift <= tolerance:
        report.add(
            "achieved_fraction",
            "pass",
            f"target={result.d_ref_fraction_target:.3f} achieved={result.d_ref_fraction_achieved:.3f}",
        )
    else:
        report.add(
            "achieved_fraction",
            "warn",
            f"target={result.d_ref_fraction_target:.3f} achieved={result.d_ref_fraction_achieved:.3f} "
            f"(drift {drift:.3f} exceeds {tolerance:.3f} -- expected with few, unevenly-sized "
            f"subjects; not fatal)",
        )


def validate_reference_set(registry: pd.DataFrame, result: ReferenceSetPartition) -> ValidationReport:
    report = ValidationReport(dataset_name=result.dataset_name)
    check_subject_disjointness(registry, result, report)
    check_nonempty_partition(result, report)
    check_achieved_fraction(result, report)
    return report
