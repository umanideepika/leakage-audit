import subprocess

import pandas as pd
import pytest

from leakaudit.experiment.run_experiment import _git_commit, _load_oasis_inputs


def _fake_repo(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'fake'\n")
    configs_dir = tmp_path / "configs" / "data"
    configs_dir.mkdir(parents=True)
    (configs_dir / "oasis1.yaml").write_text(
        "dataset_name: oasis1\nprocessed_dir: data/processed/oasis1\n"
    )
    return tmp_path


def test_load_oasis_inputs_raises_a_clear_error_when_d_ref_is_missing(tmp_path):
    root = _fake_repo(tmp_path)
    processed_dir = root / "data" / "processed" / "oasis1"
    processed_dir.mkdir(parents=True)
    pd.DataFrame({"image_uid": ["u1"], "group_id": ["s1"], "group_type": ["subject"]}).to_csv(
        processed_dir / "identity_registry.csv", index=False
    )
    pd.DataFrame({"subject_id": ["s1"], "has_imaging": [True], "CDR": [0.0]}).to_csv(
        processed_dir / "clinical_metadata.csv", index=False
    )
    # deliberately do not write data/processed/splits/oasis1/d_ref_partition.csv

    with pytest.raises(FileNotFoundError, match="run M4a first"):
        _load_oasis_inputs(root)


def test_load_oasis_inputs_reads_all_three_real_files_when_present(tmp_path):
    root = _fake_repo(tmp_path)
    processed_dir = root / "data" / "processed" / "oasis1"
    processed_dir.mkdir(parents=True)
    pd.DataFrame({"image_uid": ["u1"], "group_id": ["s1"], "group_type": ["subject"]}).to_csv(
        processed_dir / "identity_registry.csv", index=False
    )
    pd.DataFrame({"subject_id": ["s1"], "has_imaging": [True], "CDR": [0.0]}).to_csv(
        processed_dir / "clinical_metadata.csv", index=False
    )
    splits_dir = root / "data" / "processed" / "splits" / "oasis1"
    splits_dir.mkdir(parents=True)
    pd.DataFrame({"image_uid": ["u1"], "partition": ["working_set"]}).to_csv(
        splits_dir / "d_ref_partition.csv", index=False
    )

    registry, clinical, d_ref = _load_oasis_inputs(root)

    assert len(registry) == 1
    assert len(clinical) == 1
    assert len(d_ref) == 1


def test_git_commit_returns_a_real_hash_in_this_repository():
    root = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()
    from pathlib import Path

    commit = _git_commit(Path(root))

    assert commit != "unknown"
    assert len(commit) == 40  # a full SHA-1 hex hash


def test_git_commit_falls_back_to_unknown_outside_a_repo(tmp_path):
    commit = _git_commit(tmp_path)
    assert commit == "unknown"
