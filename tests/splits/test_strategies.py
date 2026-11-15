import numpy as np
import pandas as pd
import pytest

from leakaudit.splits.strategies import _greedily_pack_groups_to_target, grouped_split, random_split


def _registry(rows):
    return pd.DataFrame(rows, columns=["image_uid", "group_id"])


def test_random_split_covers_every_id_exactly_once():
    ids = [f"u{i}" for i in range(50)]
    split = random_split(ids, seed=0, test_fraction=0.2)
    assert sorted(split.index) == sorted(ids)
    assert set(split.values) <= {"train", "test"}


def test_random_split_is_deterministic_given_a_seed():
    ids = [f"u{i}" for i in range(50)]
    first = random_split(ids, seed=42)
    second = random_split(ids, seed=42)
    assert first.equals(second)


def test_random_split_differs_across_seeds():
    ids = [f"u{i}" for i in range(50)]
    a = random_split(ids, seed=1)
    b = random_split(ids, seed=2)
    assert not a.equals(b)


def test_random_split_approximates_test_fraction():
    ids = [f"u{i}" for i in range(1000)]
    split = random_split(ids, seed=0, test_fraction=0.2)
    fraction = (split == "test").mean()
    assert 0.15 < fraction < 0.25


def test_grouped_split_never_splits_a_group():
    rows = []
    for g in range(30):
        for member in range(4):
            rows.append([f"g{g}_m{member}", f"g{g}"])
    registry = _registry(rows)

    split = grouped_split(registry, seed=0, test_fraction=0.3)

    merged = registry.merge(split.rename("fold"), left_on="image_uid", right_index=True)
    folds_per_group = merged.groupby("group_id")["fold"].nunique()
    assert (folds_per_group == 1).all()


def test_grouped_split_covers_every_record_exactly_once():
    rows = [[f"u{i}", f"g{i % 10}"] for i in range(100)]
    registry = _registry(rows)

    split = grouped_split(registry, seed=0, test_fraction=0.25)

    assert sorted(split.index) == sorted(registry["image_uid"])
    assert set(split.values) <= {"train", "test"}


def test_grouped_split_approximates_test_fraction_at_the_record_level():
    rows = [[f"u{i}", f"g{i % 20}"] for i in range(400)]
    registry = _registry(rows)

    split = grouped_split(registry, seed=0, test_fraction=0.2)

    fraction = (split == "test").mean()
    assert 0.1 < fraction < 0.3


def test_pack_groups_never_exceeds_available_groups():
    sizes = pd.Series({"g1": 3, "g2": 5, "g3": 2})
    rng = np.random.default_rng(0)

    picked = _greedily_pack_groups_to_target(sizes, rng, target_test_records=100)

    assert picked == {"g1", "g2", "g3"}  # can't reach 100 records, takes everything


def test_pack_groups_respects_a_restricted_group_ids_subset():
    sizes = pd.Series({"g1": 3, "g2": 5, "g3": 2})
    rng = np.random.default_rng(0)

    picked = _greedily_pack_groups_to_target(
        sizes, rng, target_test_records=10, group_ids=np.array(["g1", "g3"], dtype=object)
    )

    assert picked <= {"g1", "g3"}  # g2 was never eligible for selection
    assert "g2" not in picked


def test_pack_groups_handles_an_empty_group_ids_array():
    sizes = pd.Series({"g1": 3})
    rng = np.random.default_rng(0)

    picked = _greedily_pack_groups_to_target(
        sizes, rng, target_test_records=10, group_ids=np.array([], dtype=object)
    )

    assert picked == set()


def test_grouped_split_is_deterministic_given_a_seed():
    rows = [[f"u{i}", f"g{i % 10}"] for i in range(50)]
    registry = _registry(rows)

    first = grouped_split(registry, seed=7)
    second = grouped_split(registry, seed=7)

    assert first.sort_index().equals(second.sort_index())


def test_stratified_grouped_split_keeps_groups_whole_and_every_class_in_train():
    from leakaudit.splits.strategies import stratified_grouped_split

    groups = {f"N{i}": "Non" for i in range(30)} | {f"M{i}": "Mild" for i in range(6)} | {"X0": "Moderate"}
    rows = [(f"{g}_{k}", g) for g in groups for k in range(4)]
    registry = pd.DataFrame(rows, columns=["image_uid", "group_id"])
    strata = pd.Series(groups)
    for seed in range(10):
        fold = stratified_grouped_split(registry, strata, seed, test_fraction=0.2)
        per_group = registry.assign(fold=fold.to_numpy()).groupby("group_id")["fold"].nunique()
        assert (per_group == 1).all()  # no group crosses
        train_groups = set(registry.loc[fold.to_numpy() == "train", "group_id"])
        assert {strata[g] for g in train_groups} == {"Non", "Mild", "Moderate"}
        assert "X0" in train_groups  # singleton stratum stays in train
        test_groups = set(registry.loc[fold.to_numpy() == "test", "group_id"])
        assert any(strata[g] == "Mild" for g in test_groups) and any(strata[g] == "Non" for g in test_groups)
    with pytest.raises(ValueError, match="no stratum"):
        stratified_grouped_split(registry, strata.drop("X0"), 0)
