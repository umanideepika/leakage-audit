"""Reference set D_ref: a fixed, subject-disjoint held-out partition.

D_ref is built once per dataset and is what all leakage effects are measured
against. It is a `grouped_split` whose test side is kept permanently. Only a
subject-type registry qualifies: Kaggle has no patient key, so a Kaggle
reference set could share patients with the working set.

The default D_ref fraction of 0.2 matches the test fraction used elsewhere.
It is a convention, not a derived value.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from leakaudit.leakage_types import resolve_registry_group_type
from leakaudit.splits.strategies import grouped_split

DEFAULT_D_REF_FRACTION = 0.2


@dataclass(frozen=True)
class ReferenceSetPartition:
    dataset_name: str
    seed: int
    d_ref_fraction_target: float
    partition: pd.Series  # indexed by image_uid, values "working_set" | "d_ref"
    n_records: int
    n_working_set: int
    n_d_ref: int
    d_ref_fraction_achieved: float


def construct_reference_set(
    registry: pd.DataFrame,
    dataset_name: str,
    seed: int,
    d_ref_fraction: float = DEFAULT_D_REF_FRACTION,
) -> ReferenceSetPartition:
    if not 0.0 < d_ref_fraction < 1.0:
        raise ValueError(f"d_ref_fraction must be in (0, 1), got {d_ref_fraction}")

    group_type = resolve_registry_group_type(registry)
    if group_type != "subject":
        raise ValueError(
            f"cannot construct a reference set from a registry of group_type {group_type!r} "
            f"(only a subject-disjoint partition is a valid reference set; a registry "
            f"without real patient identity, such as Kaggle's content-duplicate registry, "
            f"cannot host one)"
        )

    fold = grouped_split(registry, seed=seed, test_fraction=d_ref_fraction)
    partition = fold.map({"test": "d_ref", "train": "working_set"})
    partition.name = "partition"

    n_records = len(partition)
    n_d_ref = int((partition == "d_ref").sum())

    return ReferenceSetPartition(
        dataset_name=dataset_name,
        seed=seed,
        d_ref_fraction_target=d_ref_fraction,
        partition=partition,
        n_records=n_records,
        n_working_set=n_records - n_d_ref,
        n_d_ref=n_d_ref,
        d_ref_fraction_achieved=(n_d_ref / n_records) if n_records else 0.0,
    )
