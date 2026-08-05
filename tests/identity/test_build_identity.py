import pandas as pd
import pytest

from leakaudit.identity.build_identity import build_kaggle, build_oasis


def _fake_repo(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'fake'\n")

    configs_dir = tmp_path / "configs" / "data"
    configs_dir.mkdir(parents=True)
    (configs_dir / "kaggle_alzheimer_4class.yaml").write_text(
        "dataset_name: kaggle_alzheimer_4class\n"
        "processed_dir: data/processed/kaggle_alzheimer_4class\n"
    )
    (configs_dir / "oasis1.yaml").write_text(
        "dataset_name: oasis1\nprocessed_dir: data/processed/oasis1\n"
    )
    return tmp_path


def _write_kaggle_inventory(root):
    processed_dir = root / "data" / "processed" / "kaggle_alzheimer_4class"
    processed_dir.mkdir(parents=True)
    df = pd.DataFrame(
        {
            "image_uid": ["u1", "u2", "u3"],
            "dataset_digest": ["digest1"] * 3,
            "class_label": ["A", "A", "B"],
            "exact_cluster_id": ["exact-000000", "exact-000000", None],
            "near_dup_cluster_id": ["near-000000", "near-000000", None],
        }
    )
    df.to_csv(processed_dir / "inventory.csv", index=False)
    return processed_dir


def _write_oasis_imaging(root):
    processed_dir = root / "data" / "processed" / "oasis1"
    processed_dir.mkdir(parents=True)
    df = pd.DataFrame(
        {
            "image_uid": ["u1", "u2", "u3"],
            "dataset_digest": ["digest2"] * 3,
            "subject_id": ["OAS1_0001", "OAS1_0001", "OAS1_0002"],
        }
    )
    df.to_csv(processed_dir / "imaging_inventory.csv", index=False)
    return processed_dir


def test_build_kaggle_reads_m0_csv_and_writes_registry(tmp_path):
    root = _fake_repo(tmp_path)
    processed_dir = _write_kaggle_inventory(root)

    report = build_kaggle(root)

    assert report.ok
    registry = pd.read_csv(processed_dir / "identity_registry.csv")
    assert set(registry["group_id"]) == {"near-000000", "u3"}
    assert (processed_dir / "identity_validation_report.csv").is_file()

    summary = pd.read_csv(root / "data" / "processed" / "identity_summary.csv")
    row = summary.loc[summary["dataset_name"] == "kaggle_alzheimer_4class"].iloc[0]
    assert row["n_groups"] == 2
    assert row["largest_group_size"] == 2


def test_build_oasis_reads_m0_csv_and_writes_registry(tmp_path):
    root = _fake_repo(tmp_path)
    processed_dir = _write_oasis_imaging(root)

    report = build_oasis(root)

    assert report.ok
    registry = pd.read_csv(processed_dir / "identity_registry.csv")
    assert set(registry["group_id"]) == {"OAS1_0001", "OAS1_0002"}


def test_summary_table_merges_across_both_datasets_without_clobbering(tmp_path):
    root = _fake_repo(tmp_path)
    _write_kaggle_inventory(root)
    _write_oasis_imaging(root)

    build_kaggle(root)
    build_oasis(root)

    summary = pd.read_csv(root / "data" / "processed" / "identity_summary.csv")
    assert set(summary["dataset_name"]) == {"kaggle_alzheimer_4class", "oasis1"}


def test_build_kaggle_raises_a_clear_error_when_m0_output_is_missing(tmp_path):
    root = _fake_repo(tmp_path)
    # deliberately do not write inventory.csv

    with pytest.raises(FileNotFoundError, match="run M0 first"):
        build_kaggle(root)


def test_build_kaggle_reports_failure_on_a_cross_class_group(tmp_path):
    # build_kaggle() returns the report without raising -- same contract as
    # build_inventory.py's build_*: main() prints the full report before
    # raising, so a real failure isn't hidden behind a bare traceback. The
    # report itself must reflect the failure, and raise_if_failed() must
    # actually raise when called.
    root = _fake_repo(tmp_path)
    processed_dir = root / "data" / "processed" / "kaggle_alzheimer_4class"
    processed_dir.mkdir(parents=True)
    df = pd.DataFrame(
        {
            "image_uid": ["u1", "u2"],
            "dataset_digest": ["digest1"] * 2,
            "class_label": ["A", "B"],  # a duplicate cluster spanning two classes
            "exact_cluster_id": ["exact-000000", "exact-000000"],
            "near_dup_cluster_id": ["near-000000", "near-000000"],
        }
    )
    df.to_csv(processed_dir / "inventory.csv", index=False)

    report = build_kaggle(root)

    assert not report.ok
    with pytest.raises(Exception):
        report.raise_if_failed()
