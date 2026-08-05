import pytest

from leakaudit.utils.config import load_yaml


def test_load_yaml_reads_mapping(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("dataset_name: example\nraw_dir: data/raw/example\n")

    config = load_yaml(path)

    assert config == {"dataset_name": "example", "raw_dir": "data/raw/example"}


def test_load_yaml_rejects_non_mapping_top_level(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("- a\n- b\n")

    with pytest.raises(ValueError):
        load_yaml(path)
