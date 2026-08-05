"""Repository-root resolution, so configs can name paths relative to the repo
rather than any module hard-coding an absolute or `../../`-relative path."""

from __future__ import annotations

from pathlib import Path

_ROOT_MARKER = "pyproject.toml"


def find_repo_root(start: Path | None = None) -> Path:
    """Walk upward from `start` (default: this file's location) until a
    directory containing `pyproject.toml` is found."""
    here = (start or Path(__file__)).resolve()
    for candidate in (here, *here.parents):
        if (candidate / _ROOT_MARKER).is_file():
            return candidate
    raise FileNotFoundError(f"no {_ROOT_MARKER} found above {here}")


def resolve(relative_path: str, root: Path | None = None) -> Path:
    """Resolve a repo-relative path (as stored in a config file) to an absolute Path."""
    return (root or find_repo_root()) / relative_path
