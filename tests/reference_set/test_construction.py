import pandas as pd
import pytest

from leakaudit.reference_set.construction import construct_reference_set


def _subject_registry(n_groups=30, group_size=4):
    rows = []
    for g in range(n_groups):
        for m in range(group_size):
            rows.append({"image_uid": f"g{g}_m{m}", "group_id": f"g{g}", "group_type": "subject"})
    return pd.DataFrame(rows)


def _content_duplicate_registry(n_groups=30, group_size=4):
    rows = []
    for g in range(n_groups):
        for m in range(group_size):
            rows.append(
                {"image_uid": f"g{g}_m{m}", "group_id": f"g{g}", "group_type": "content_duplicate"}
            )
    return pd.DataFrame(rows)


def test_partition_is_subject_disjoint():
    registry = _subject_registry()
    result = construct_reference_set(registry, "synthetic", seed=0, d_ref_fraction=0.2)

    merged = registry.merge(result.partition.rename("partition"), left_on="image_uid", right_index=True)
    per_group = merged.groupby("group_id")["partition"].nunique()
    assert (per_group == 1).all()


def test_partition_covers_every_record_exactly_once():
    registry = _subject_registry()
    result = construct_reference_set(registry, "synthetic", seed=0, d_ref_fraction=0.2)

    assert result.n_records == len(registry)
    assert result.n_working_set + result.n_d_ref == result.n_records
    assert sorted(result.partition.index) == sorted(registry["image_uid"])
    assert set(result.partition.values) <= {"working_set", "d_ref"}


def test_achieved_fraction_is_approximately_the_target():
    registry = _subject_registry(n_groups=100, group_size=4)
    result = construct_reference_set(registry, "synthetic", seed=0, d_ref_fraction=0.2)

    assert 0.1 < result.d_ref_fraction_achieved < 0.3


def test_deterministic_given_a_seed():
    registry = _subject_registry()
    first = construct_reference_set(registry, "synthetic", seed=7, d_ref_fraction=0.2)
    second = construct_reference_set(registry, "synthetic", seed=7, d_ref_fraction=0.2)

    assert first.partition.sort_index().equals(second.partition.sort_index())


def test_different_seeds_can_produce_different_partitions():
    registry = _subject_registry()
    a = construct_reference_set(registry, "synthetic", seed=1, d_ref_fraction=0.2)
    b = construct_reference_set(registry, "synthetic", seed=2, d_ref_fraction=0.2)

    assert not a.partition.sort_index().equals(b.partition.sort_index())


def test_refuses_a_content_duplicate_registry():
    registry = _content_duplicate_registry()
    with pytest.raises(ValueError, match="cannot construct a reference set"):
        construct_reference_set(registry, "synthetic", seed=0, d_ref_fraction=0.2)


def test_refuses_an_empty_registry():
    registry = pd.DataFrame({"image_uid": [], "group_id": [], "group_type": []})
    with pytest.raises(ValueError, match="cannot construct a reference set"):
        construct_reference_set(registry, "synthetic", seed=0, d_ref_fraction=0.2)


@pytest.mark.parametrize("d_ref_fraction", [0.0, 1.0, -0.1, 1.1])
def test_raises_on_d_ref_fraction_out_of_range(d_ref_fraction):
    registry = _subject_registry()
    with pytest.raises(ValueError, match="d_ref_fraction"):
        construct_reference_set(registry, "synthetic", seed=0, d_ref_fraction=d_ref_fraction)
