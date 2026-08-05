"""Shared vocabulary for the leakage types keyed to an M1 identity registry's
`group_type`. Used by both `audits/structural.py` (detection) and
`injection/` (construction) so the mapping and the registry-shape checks are
defined once, not maintained as two independently-editable copies that could
silently drift apart.
"""

from __future__ import annotations

import pandas as pd

# Which M1 group_type each leakage type requires. A mismatch -- e.g. asking
# for L3 (subject) leakage against Kaggle's content-duplicate registry --
# means there is nothing valid to detect or inject, which is what keeps
# methodology §5/§8's frozen "Kaggle is undecidable for L3" finding true of
# the code's behavior, not just of the prose.
REQUIRED_GROUP_TYPE = {"L2": "content_duplicate", "L3": "subject"}


def validate_group_id_present(registry: pd.DataFrame) -> None:
    """Raises `ValueError` if any row has a null `group_id`. `groupby()`
    silently drops null keys, which would let that record escape whatever
    computation is being done over groups entirely -- never checked for a
    split violation (detection), or always defaulting to one fold regardless
    of the requested severity (injection). Either way, a silent wrong result
    rather than a visible failure, so both `resolve_registry_group_type` and
    `injection.severity_split.inject_severity_split` call this directly
    rather than each carrying their own copy of the same check.
    """
    if registry["group_id"].isna().any():
        n_missing = int(registry["group_id"].isna().sum())
        raise ValueError(f"{n_missing} registry records have a null group_id")


def resolve_registry_group_type(registry: pd.DataFrame) -> str | None:
    """The registry's single `group_type`, or `None` if `registry` is empty.

    Raises `ValueError` if the registry is non-empty but malformed: a null
    `group_id` (see `validate_group_id_present`), or more than one distinct
    `group_type` (trusting an arbitrary row would silently apply one
    dataset's identity semantics to another dataset's records if a caller
    ever merged registries). Both are always a caller error, never a
    legitimate state -- there's no verdict that could correctly represent a
    malformed registry, only a wrong one.
    """
    if registry.empty:
        return None

    validate_group_id_present(registry)

    distinct = registry["group_type"].unique()
    if len(distinct) > 1:
        raise ValueError(f"registry has more than one group_type: {sorted(distinct)}")

    return distinct[0]
