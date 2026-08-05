import pandas as pd
import pytest

from leakaudit.data.validate import (
    ValidationReport,
    check_duplicate_cluster_purity,
    check_kaggle_decodability,
    check_kaggle_filename_classification,
    check_oasis_acquisition_completeness,
    check_oasis_clinical_crossref,
    check_oasis_hdr_presence,
    check_raw_immutability,
    snapshot_raw_dir,
    validate_kaggle,
)


def _report():
    return ValidationReport(dataset_name="test")


# --- raw immutability -------------------------------------------------------


def test_snapshot_and_check_raw_immutability_pass_when_untouched(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / ".DS_Store").write_bytes(b"cruft")  # must be excluded

    before = snapshot_raw_dir(tmp_path)
    after = snapshot_raw_dir(tmp_path)
    report = _report()
    check_raw_immutability(before, after, report)

    assert report.ok
    assert report.checks[0].status == "pass"


def test_check_raw_immutability_fails_on_content_change(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    before = snapshot_raw_dir(tmp_path)
    (tmp_path / "a.jpg").write_bytes(b"changed")
    after = snapshot_raw_dir(tmp_path)

    report = _report()
    check_raw_immutability(before, after, report)

    assert not report.ok


# --- kaggle decodability -----------------------------------------------------


def test_check_kaggle_decodability_passes_when_all_decodable():
    inventory = pd.DataFrame({"relative_path": ["a.jpg"], "decodable": [True]})
    report = _report()
    check_kaggle_decodability(inventory, report)
    assert report.ok


def test_check_kaggle_decodability_fails_on_any_undecodable_row():
    inventory = pd.DataFrame({"relative_path": ["a.jpg", "b.jpg"], "decodable": [True, False]})
    report = _report()
    check_kaggle_decodability(inventory, report)
    assert not report.ok


# --- kaggle filename classification -----------------------------------------


def test_check_kaggle_filename_classification_passes_on_known_kinds():
    inventory = pd.DataFrame({"relative_path": ["a.jpg"], "filename_kind": ["uuid"]})
    report = _report()
    check_kaggle_filename_classification(inventory, report)
    assert report.ok


def test_check_kaggle_filename_classification_fails_on_unrecognized():
    inventory = pd.DataFrame({"relative_path": ["a.jpg"], "filename_kind": ["unrecognized"]})
    report = _report()
    check_kaggle_filename_classification(inventory, report)
    assert not report.ok


# --- duplicate cluster purity -------------------------------------------------


def test_check_duplicate_cluster_purity_passes_when_no_cluster_spans_classes():
    clusters = pd.DataFrame({"cluster_id": ["exact-000000"], "spans_multiple_classes": [False]})
    report = _report()
    check_duplicate_cluster_purity(clusters, report)
    assert report.ok


def test_check_duplicate_cluster_purity_fails_when_a_cluster_spans_classes():
    clusters = pd.DataFrame({"cluster_id": ["near-000000"], "spans_multiple_classes": [True]})
    report = _report()
    check_duplicate_cluster_purity(clusters, report)
    assert not report.ok


def test_validate_kaggle_composes_all_three_checks():
    inventory = pd.DataFrame(
        {"relative_path": ["a.jpg"], "decodable": [True], "filename_kind": ["uuid"]}
    )
    clusters = pd.DataFrame({"cluster_id": [], "spans_multiple_classes": []})
    report = validate_kaggle(inventory, clusters)
    assert {c.name for c in report.checks} == {
        "kaggle_decodability",
        "kaggle_filename_classification",
        "duplicate_cluster_purity",
    }
    assert report.ok


# --- oasis hdr presence -------------------------------------------------------


def test_check_oasis_hdr_presence_passes_when_all_present():
    imaging = pd.DataFrame({"img_relative_path": ["a.img"], "hdr_relative_path": ["a.hdr"]})
    report = _report()
    check_oasis_hdr_presence(imaging, report)
    assert report.ok


def test_check_oasis_hdr_presence_fails_when_missing():
    imaging = pd.DataFrame({"img_relative_path": ["a.img"], "hdr_relative_path": [None]})
    report = _report()
    check_oasis_hdr_presence(imaging, report)
    assert not report.ok


# --- oasis acquisition completeness: non-fatal by design ---------------------


def test_check_oasis_acquisition_completeness_passes_at_four():
    imaging = pd.DataFrame(
        {"session_id": ["s1"] * 4, "scan_number": [1, 2, 3, 4]}
    )
    report = _report()
    check_oasis_acquisition_completeness(imaging, report)
    assert report.checks[0].status == "pass"


def test_check_oasis_acquisition_completeness_warns_not_fails_below_four():
    imaging = pd.DataFrame({"session_id": ["s1"] * 3, "scan_number": [1, 2, 3]})
    report = _report()
    check_oasis_acquisition_completeness(imaging, report)
    assert report.checks[0].status == "warn"
    assert report.ok  # a warning must not trip raise_if_failed


# --- oasis clinical cross-reference -------------------------------------------


def test_check_oasis_clinical_crossref_passes_when_imaging_is_covered():
    imaging = pd.DataFrame({"session_id": ["s1"], "has_clinical_row": [True]})
    clinical = pd.DataFrame({"ID": ["s1", "s2"], "has_imaging": [True, False]})
    report = _report()
    check_oasis_clinical_crossref(imaging, clinical, report)
    assert report.ok


def test_check_oasis_clinical_crossref_fails_when_imaging_is_orphaned():
    imaging = pd.DataFrame({"session_id": ["s1"], "has_clinical_row": [False]})
    clinical = pd.DataFrame({"ID": ["s2"], "has_imaging": [False]})
    report = _report()
    check_oasis_clinical_crossref(imaging, clinical, report)
    assert not report.ok


# --- report semantics ---------------------------------------------------------


def test_raise_if_failed_ignores_warnings():
    report = _report()
    report.add("some_check", "warn", "a soft finding")
    report.raise_if_failed()  # must not raise


def test_raise_if_failed_raises_on_failure():
    report = _report()
    report.add("some_check", "fail", "a hard finding")
    with pytest.raises(Exception):
        report.raise_if_failed()
