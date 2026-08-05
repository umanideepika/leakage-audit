from leakaudit.utils.paths import find_repo_root, resolve


def test_find_repo_root_locates_pyproject():
    root = find_repo_root()
    assert (root / "pyproject.toml").is_file()


def test_resolve_joins_relative_path_to_root(tmp_path):
    result = resolve("data/raw", root=tmp_path)
    assert result == tmp_path / "data/raw"
