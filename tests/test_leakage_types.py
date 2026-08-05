import pandas as pd
import pytest

from leakaudit.leakage_types import resolve_registry_group_type


def test_returns_none_for_empty_registry():
    registry = pd.DataFrame({"group_id": [], "group_type": []})
    assert resolve_registry_group_type(registry) is None


def test_returns_the_single_group_type():
    registry = pd.DataFrame({"group_id": ["g1", "g2"], "group_type": ["subject", "subject"]})
    assert resolve_registry_group_type(registry) == "subject"


def test_raises_on_null_group_id():
    registry = pd.DataFrame({"group_id": ["g1", None], "group_type": ["subject", "subject"]})
    with pytest.raises(ValueError, match="null group_id"):
        resolve_registry_group_type(registry)


def test_raises_on_heterogeneous_group_type():
    registry = pd.DataFrame({"group_id": ["g1", "g2"], "group_type": ["subject", "content_duplicate"]})
    with pytest.raises(ValueError, match="more than one group_type"):
        resolve_registry_group_type(registry)
