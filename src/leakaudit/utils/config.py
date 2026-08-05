"""Loading for the declarative YAML configs under `configs/`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a single YAML config file into a plain dict."""
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"expected a YAML mapping at top level: {path}")
    return data
