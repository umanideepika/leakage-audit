"""Constructs the reference set D_ref (methodology §6.1): a one-time,
subject-disjoint partition of a dataset's identity registry into a working
set and a held-out reference set — "the protocol's measuring instrument"
against which every quantity in §6.3 will be defined.

Only a subject-type registry can produce one. Methodology §6.1 is explicit:
"Only OASIS-1 can host a reference set. The Kaggle corpus has no patient
key... a reference set that may share a patient with the working set is not
an instrument." `construct_reference_set` refuses anything else rather than
silently building a duplicate-disjoint-but-not-subject-disjoint substitute.

Reuses `splits.strategies.grouped_split` directly rather than a second
implementation of "whole groups, greedily packed to a target fraction": a
reference set IS a grouped split — the only thing that distinguishes it is
that its smaller side is designated a permanent, once-per-dataset artifact
instead of a per-trial test fold, and that designation happens here, not in
a new partitioning algorithm.

The frozen methodology does not specify an exact D_ref fraction. This module
defaults to 0.2, matching the test_fraction convention used throughout M2
and M3 — a documented choice, not one derived from the frozen text, and open
to revision once real model-fitting requirements (a future milestone) make
clear what D_ref needs to support.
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
            f"(methodology §6.1: only a subject-disjoint partition is a valid measuring "
            f"instrument — a registry lacking real patient identity, e.g. Kaggle's "
            f"content-duplicate registry, cannot host one)"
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
