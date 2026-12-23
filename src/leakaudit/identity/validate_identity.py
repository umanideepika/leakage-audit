"""Validation checks for the identity registry, reported via `ValidationReport`."""

from __future__ import annotations

import pandas as pd

from leakaudit.data.validate import ValidationReport


def check_group_completeness(registry: pd.DataFrame, report: ValidationReport) -> None:
    missing = registry["group_id"].isna()
    if not missing.any():
        report.add("group_completeness", "pass", f"all {len(registry)} records have a group_id")
    else:
        report.add("group_completeness", "fail", f"{int(missing.sum())} records have no group_id")


def check_exact_nested_in_near(inventory: pd.DataFrame, report: ValidationReport) -> None:
    """Check that each exact-duplicate cluster maps to one near-duplicate cluster.

    `build_kaggle_identity` relies on this. It should hold by construction,
    but a hashing or decoding bug could break it.
    """
    sub = inventory.loc[inventory["exact_cluster_id"].notna()]
    if sub.empty:
        report.add("exact_nested_in_near", "pass", "no exact-duplicate clusters present")
        return
    spanning = sub.groupby("exact_cluster_id")["near_dup_cluster_id"].nunique()
    bad = spanning.loc[spanning > 1]
    if bad.empty:
        report.add(
            "exact_nested_in_near", "pass", "every exact cluster maps to exactly one near-duplicate cluster"
        )
    else:
        report.add(
            "exact_nested_in_near",
            "fail",
            f"{len(bad)} exact clusters span multiple near-duplicate clusters: {list(bad.index)[:10]}",
        )


def check_reconstructed_group_purity(
    registry: pd.DataFrame, inventory: pd.DataFrame, report: ValidationReport
) -> None:
    """Check that no final group_id spans more than one class label.

    Purity of the source cluster columns does not guarantee purity of the
    coalesced groups.
    """
    merged = registry.merge(inventory[["image_uid", "class_label"]], on="image_uid", how="left")
    spans = merged.groupby("group_id")["class_label"].nunique()
    bad = spans.loc[spans > 1]
    if bad.empty:
        report.add(
            "reconstructed_group_purity", "pass", "no reconstructed group spans more than one class label"
        )
    else:
        report.add(
            "reconstructed_group_purity",
            "fail",
            f"{len(bad)} groups span multiple classes: {list(bad.index)[:10]}",
        )


def check_oasis_group_matches_source(
    registry: pd.DataFrame, imaging_inventory: pd.DataFrame, report: ValidationReport
) -> None:
    merged = registry.merge(
        imaging_inventory[["image_uid", "subject_id"]], on="image_uid", how="left"
    )
    mismatched = merged["group_id"] != merged["subject_id"]
    if not mismatched.any():
        report.add(
            "oasis_group_matches_source", "pass", "every registry group_id matches the source subject_id"
        )
    else:
        report.add(
            "oasis_group_matches_source", "fail", f"{int(mismatched.sum())} rows mismatch their source subject_id"
        )


def validate_kaggle_identity(registry: pd.DataFrame, inventory: pd.DataFrame) -> ValidationReport:
    report = ValidationReport(dataset_name="kaggle_alzheimer_4class")
    check_group_completeness(registry, report)
    check_exact_nested_in_near(inventory, report)
    check_reconstructed_group_purity(registry, inventory, report)
    return report


def validate_oasis_identity(registry: pd.DataFrame, imaging_inventory: pd.DataFrame) -> ValidationReport:
    report = ValidationReport(dataset_name="oasis1")
    check_group_completeness(registry, report)
    check_oasis_group_matches_source(registry, imaging_inventory, report)
    return report
