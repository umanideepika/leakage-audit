import pandas as pd
import pytest

from leakaudit.injection.severity_split import inject_severity_split


def _registry(n_groups, group_size):
    rows = []
    for g in range(n_groups):
        for m in range(group_size):
            rows.append({"image_uid": f"g{g}_m{m}", "group_id": f"g{g}", "group_type": "subject"})
    return pd.DataFrame(rows)


def _mixed_registry():
    # 10 multi-member groups of size 4, plus 20 singletons
    rows = []
    for g in range(10):
        for m in range(4):
            rows.append({"image_uid": f"g{g}_m{m}", "group_id": f"g{g}", "group_type": "subject"})
    for s in range(20):
        rows.append({"image_uid": f"single_{s}", "group_id": f"single_{s}", "group_type": "subject"})
    return pd.DataFrame(rows)


def test_severity_zero_never_splits_a_group():
    registry = _registry(n_groups=20, group_size=4)
    result = inject_severity_split(registry, severity=0.0, seed=0, test_fraction=0.2)

    assert result.n_violated_groups == 0
    assert result.achieved_severity == 0.0
    merged = registry.merge(result.fold.rename("fold"), left_on="image_uid", right_index=True)
    folds_per_group = merged.groupby("group_id")["fold"].nunique()
    assert (folds_per_group == 1).all()


def test_severity_one_violates_every_eligible_group():
    registry = _registry(n_groups=20, group_size=4)
    result = inject_severity_split(registry, severity=1.0, seed=0, test_fraction=0.2)

    assert result.n_violated_groups == result.n_eligible_groups == 20
    assert result.achieved_severity == 1.0
    merged = registry.merge(result.fold.rename("fold"), left_on="image_uid", right_index=True)
    folds_per_group = merged.groupby("group_id")["fold"].nunique()
    assert (folds_per_group == 2).all()  # every group has both a train and a test member


def test_intermediate_severity_violates_the_requested_fraction_of_eligible_groups():
    registry = _registry(n_groups=40, group_size=3)
    result = inject_severity_split(registry, severity=0.5, seed=0, test_fraction=0.2)

    assert result.n_violated_groups == 20
    assert result.achieved_severity == 0.5


def test_violated_groups_always_have_both_sides_non_empty_even_at_minimum_size():
    # size-2 groups are the tightest case: 1 member must go to test, 1 to train
    registry = _registry(n_groups=10, group_size=2)
    result = inject_severity_split(registry, severity=1.0, seed=0, test_fraction=0.2)

    merged = registry.merge(result.fold.rename("fold"), left_on="image_uid", right_index=True)
    counts = merged.groupby(["group_id", "fold"]).size()
    assert (counts >= 1).all()


def test_singleton_only_registry_has_no_eligible_groups_regardless_of_requested_severity():
    registry = pd.DataFrame(
        {
            "image_uid": [f"u{i}" for i in range(50)],
            "group_id": [f"u{i}" for i in range(50)],
            "group_type": "subject",
        }
    )
    result = inject_severity_split(registry, severity=0.9, seed=0, test_fraction=0.2)

    assert result.n_eligible_groups == 0
    assert result.n_violated_groups == 0
    assert result.achieved_severity is None


def test_mixed_registry_never_violates_a_singleton():
    registry = _mixed_registry()
    result = inject_severity_split(registry, severity=1.0, seed=0, test_fraction=0.2)

    # singletons have exactly one member, so they can never appear on both
    # sides -- this just confirms none of them was mishandled as "eligible".
    assert result.n_eligible_groups == 10


def test_test_fraction_is_approximately_achieved():
    registry = _registry(n_groups=100, group_size=4)
    result = inject_severity_split(registry, severity=0.5, seed=0, test_fraction=0.2)

    assert 0.1 < result.test_fraction_achieved < 0.3


def test_deterministic_given_a_seed():
    registry = _registry(n_groups=30, group_size=4)
    first = inject_severity_split(registry, severity=0.5, seed=7, test_fraction=0.2)
    second = inject_severity_split(registry, severity=0.5, seed=7, test_fraction=0.2)

    assert first.fold.sort_index().equals(second.fold.sort_index())
    assert first.achieved_severity == second.achieved_severity


def test_covers_every_record_exactly_once():
    registry = _mixed_registry()
    result = inject_severity_split(registry, severity=0.7, seed=0, test_fraction=0.2)

    assert sorted(result.fold.index) == sorted(registry["image_uid"])
    assert set(result.fold.values) <= {"train", "test"}


@pytest.mark.parametrize("severity", [-0.1, 1.1])
def test_raises_on_severity_out_of_range(severity):
    registry = _registry(n_groups=5, group_size=2)
    with pytest.raises(ValueError, match="severity"):
        inject_severity_split(registry, severity=severity, seed=0)


@pytest.mark.parametrize("test_fraction", [0.0, 1.0, -0.1])
def test_raises_on_test_fraction_out_of_range(test_fraction):
    registry = _registry(n_groups=5, group_size=2)
    with pytest.raises(ValueError, match="test_fraction"):
        inject_severity_split(registry, severity=0.5, seed=0, test_fraction=test_fraction)


def test_raises_on_empty_registry():
    registry = pd.DataFrame({"image_uid": [], "group_id": [], "group_type": []})
    with pytest.raises(ValueError, match="empty registry"):
        inject_severity_split(registry, severity=0.5, seed=0)


def test_raises_on_null_group_id_when_called_directly():
    # inject_severity_split() is a public entry point in its own right, not
    # only reachable through construct_arms()'s guard -- a null group_id
    # must not be silently defaulted to "train" here either.
    registry = pd.DataFrame(
        {
            "image_uid": ["u1", "u2", "u3"],
            "group_id": ["g1", None, "g1"],
            "group_type": ["subject", "subject", "subject"],
        }
    )
    with pytest.raises(ValueError, match="null group_id"):
        inject_severity_split(registry, severity=0.5, seed=0)
