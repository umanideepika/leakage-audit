import pandas as pd
import pytest

from leakaudit.data.validate import ValidationReport
from leakaudit.reference_set.build_reference_set import _load_registry, _write_outputs
from leakaudit.reference_set.construction import ReferenceSetPartition


def _fake_repo(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'fake'\n")
    configs_dir = tmp_path / "configs" / "data"
    configs_dir.mkdir(parents=True)
    (configs_dir / "oasis1.yaml").write_text(
        "dataset_name: oasis1\nprocessed_dir: data/processed/oasis1\n"
    )
    return tmp_path


def test_load_registry_reads_m1_output(tmp_path):
    root = _fake_repo(tmp_path)
    processed_dir = root / "data" / "processed" / "oasis1"
    processed_dir.mkdir(parents=True)
    pd.DataFrame(
        {"image_uid": ["u1"], "group_id": ["OAS1_0001"], "group_type": ["subject"]}
    ).to_csv(processed_dir / "identity_registry.csv", index=False)

    registry, resolved_dir = _load_registry(root, "oasis1")

    assert len(registry) == 1
    assert resolved_dir == processed_dir


def test_load_registry_raises_a_clear_error_when_m1_output_is_missing(tmp_path):
    root = _fake_repo(tmp_path)

    with pytest.raises(FileNotFoundError, match="run M1 first"):
        _load_registry(root, "oasis1")


def _partition_result():
    return ReferenceSetPartition(
        dataset_name="oasis1",
        seed=0,
        d_ref_fraction_target=0.2,
        partition=pd.Series({"u1": "working_set", "u2": "d_ref"}),
        n_records=2,
        n_working_set=1,
        n_d_ref=1,
        d_ref_fraction_achieved=0.5,
    )


def test_write_outputs_never_writes_the_committed_partition_on_a_failed_validation(tmp_path):
    # The regression test for the fix: a failed validation must not leave a
    # broken partition sitting in the one path this repo git-commits as
    # ground truth (methodology §10.1).
    registry = pd.DataFrame({"image_uid": ["u1", "u2"], "group_id": ["s1", "s2"]})
    report = ValidationReport(dataset_name="oasis1")
    report.add("subject_disjointness", "fail", "manufactured failure")

    processed_dir = tmp_path / "processed" / "oasis1"
    splits_dir = tmp_path / "splits" / "oasis1"

    _write_outputs(report, _partition_result(), registry, "oasis1", 0, 0.2, processed_dir, splits_dir)

    assert (processed_dir / "d_ref_validation_report.csv").is_file()
    assert not (splits_dir / "d_ref_partition.csv").is_file()


def test_write_outputs_never_overwrites_a_prior_good_partition_on_a_failed_rerun(tmp_path):
    registry = pd.DataFrame({"image_uid": ["u1", "u2"], "group_id": ["s1", "s2"]})
    processed_dir = tmp_path / "processed" / "oasis1"
    splits_dir = tmp_path / "splits" / "oasis1"

    good_report = ValidationReport(dataset_name="oasis1")
    good_report.add("subject_disjointness", "pass", "clean")
    _write_outputs(good_report, _partition_result(), registry, "oasis1", 0, 0.2, processed_dir, splits_dir)
    original_contents = (splits_dir / "d_ref_partition.csv").read_text()

    bad_report = ValidationReport(dataset_name="oasis1")
    bad_report.add("subject_disjointness", "fail", "manufactured failure on rerun")
    _write_outputs(bad_report, _partition_result(), registry, "oasis1", 0, 0.2, processed_dir, splits_dir)

    assert (splits_dir / "d_ref_partition.csv").read_text() == original_contents


def test_write_outputs_writes_the_committed_partition_on_a_passing_validation(tmp_path):
    registry = pd.DataFrame({"image_uid": ["u1", "u2"], "group_id": ["s1", "s2"]})
    report = ValidationReport(dataset_name="oasis1")
    report.add("subject_disjointness", "pass", "clean")

    processed_dir = tmp_path / "processed" / "oasis1"
    splits_dir = tmp_path / "splits" / "oasis1"

    _write_outputs(report, _partition_result(), registry, "oasis1", 0, 0.2, processed_dir, splits_dir)

    assert (splits_dir / "d_ref_partition.csv").is_file()
