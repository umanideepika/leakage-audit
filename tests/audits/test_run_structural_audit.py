import pandas as pd
import pytest

from leakaudit.audits.run_structural_audit import _load_registry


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
    # identity_registry.csv is not written

    with pytest.raises(FileNotFoundError, match="build the identity registry first"):
        _load_registry(root, "oasis1")
