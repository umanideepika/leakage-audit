"""Mapping from leakage type to the identity-registry `group_type` it needs.

Shared by `audits/structural.py` (detection) and `injection/` (construction)
so the mapping and the registry checks are defined in one place.
"""

from __future__ import annotations

import pandas as pd

# A mismatch (for example, L3 subject leakage against Kaggle's
# content-duplicate registry) means there is nothing valid to detect or
# inject. This is why Kaggle is undecidable for L3.
REQUIRED_GROUP_TYPE = {"L2": "content_duplicate", "L3": "subject"}


def validate_group_id_present(registry: pd.DataFrame) -> None:
    """Raise `ValueError` if any row has a null `group_id`.

    `groupby()` silently drops null keys, so such records would skip the
    violation check during detection or land in one fold regardless of
    severity during injection.
    """
    if registry["group_id"].isna().any():
        n_missing = int(registry["group_id"].isna().sum())
        raise ValueError(f"{n_missing} registry records have a null group_id")


def resolve_registry_group_type(registry: pd.DataFrame) -> str | None:
    """Return the registry's single `group_type`, or `None` if it is empty.

    Raises `ValueError` on a null `group_id` or on more than one distinct
    `group_type` (for example, after merging registries from two datasets).
    """
    if registry.empty:
        return None

    validate_group_id_present(registry)

    distinct = registry["group_type"].unique()
    if len(distinct) > 1:
        raise ValueError(f"registry has more than one group_type: {sorted(distinct)}")

    return distinct[0]
