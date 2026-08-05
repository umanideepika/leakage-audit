import pandas as pd

from leakaudit.data.validate import ValidationReport
from leakaudit.identity.validate_identity import (
    check_exact_nested_in_near,
    check_group_completeness,
    check_oasis_group_matches_source,
    check_reconstructed_group_purity,
    validate_kaggle_identity,
    validate_oasis_identity,
)


def _report():
    return ValidationReport(dataset_name="test")


# --- group completeness -------------------------------------------------------


def test_check_group_completeness_passes_when_all_present():
    registry = pd.DataFrame({"group_id": ["g1", "g2"]})
    report = _report()
    check_group_completeness(registry, report)
    assert report.ok


def test_check_group_completeness_fails_on_any_missing():
    registry = pd.DataFrame({"group_id": ["g1", None]})
    report = _report()
    check_group_completeness(registry, report)
    assert not report.ok


# --- exact-nested-in-near: the coalescing precondition -------------------------


def test_check_exact_nested_in_near_passes_when_property_holds():
    inventory = pd.DataFrame(
        {
            "exact_cluster_id": ["e1", "e1", None],
            "near_dup_cluster_id": ["n1", "n1", "n2"],
        }
    )
    report = _report()
    check_exact_nested_in_near(inventory, report)
    assert report.ok


def test_check_exact_nested_in_near_fails_on_a_manufactured_violation():
    # A positive control: this cannot arise from real hash output (identical
    # bytes always decode to identical pixels), but the check must catch it
    # if it somehow did — proving it isn't a check that always passes.
    inventory = pd.DataFrame(
        {
            "exact_cluster_id": ["e1", "e1"],
            "near_dup_cluster_id": ["n1", "n2"],  # same exact cluster, different near cluster
        }
    )
    report = _report()
    check_exact_nested_in_near(inventory, report)
    assert not report.ok


def test_check_exact_nested_in_near_passes_when_no_exact_clusters_exist():
    inventory = pd.DataFrame({"exact_cluster_id": [None, None], "near_dup_cluster_id": ["n1", None]})
    report = _report()
    check_exact_nested_in_near(inventory, report)
    assert report.ok


# --- reconstructed group purity -------------------------------------------------


def test_check_reconstructed_group_purity_passes_when_pure():
    registry = pd.DataFrame({"image_uid": ["u1", "u2"], "group_id": ["g1", "g1"]})
    inventory = pd.DataFrame({"image_uid": ["u1", "u2"], "class_label": ["A", "A"]})
    report = _report()
    check_reconstructed_group_purity(registry, inventory, report)
    assert report.ok


def test_check_reconstructed_group_purity_fails_on_a_manufactured_cross_class_group():
    registry = pd.DataFrame({"image_uid": ["u1", "u2"], "group_id": ["g1", "g1"]})
    inventory = pd.DataFrame({"image_uid": ["u1", "u2"], "class_label": ["A", "B"]})
    report = _report()
    check_reconstructed_group_purity(registry, inventory, report)
    assert not report.ok


# --- oasis group matches source -------------------------------------------------


def test_check_oasis_group_matches_source_passes_when_consistent():
    registry = pd.DataFrame({"image_uid": ["u1"], "group_id": ["OAS1_0001"]})
    imaging_inventory = pd.DataFrame({"image_uid": ["u1"], "subject_id": ["OAS1_0001"]})
    report = _report()
    check_oasis_group_matches_source(registry, imaging_inventory, report)
    assert report.ok


def test_check_oasis_group_matches_source_fails_on_mismatch():
    registry = pd.DataFrame({"image_uid": ["u1"], "group_id": ["OAS1_9999"]})
    imaging_inventory = pd.DataFrame({"image_uid": ["u1"], "subject_id": ["OAS1_0001"]})
    report = _report()
    check_oasis_group_matches_source(registry, imaging_inventory, report)
    assert not report.ok


# --- composed reports ------------------------------------------------------------


def test_validate_kaggle_identity_composes_all_checks_and_passes_on_clean_input():
    inventory = pd.DataFrame(
        {
            "image_uid": ["u1", "u2"],
            "exact_cluster_id": ["e1", "e1"],
            "near_dup_cluster_id": ["n1", "n1"],
            "class_label": ["A", "A"],
        }
    )
    registry = pd.DataFrame({"image_uid": ["u1", "u2"], "group_id": ["n1", "n1"]})
    report = validate_kaggle_identity(registry, inventory)
    assert {c.name for c in report.checks} == {
        "group_completeness",
        "exact_nested_in_near",
        "reconstructed_group_purity",
    }
    assert report.ok


def test_validate_oasis_identity_composes_all_checks_and_passes_on_clean_input():
    imaging_inventory = pd.DataFrame({"image_uid": ["u1"], "subject_id": ["OAS1_0001"]})
    registry = pd.DataFrame({"image_uid": ["u1"], "group_id": ["OAS1_0001"]})
    report = validate_oasis_identity(registry, imaging_inventory)
    assert {c.name for c in report.checks} == {"group_completeness", "oasis_group_matches_source"}
    assert report.ok
