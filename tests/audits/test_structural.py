import pandas as pd
import pytest

from leakaudit.audits.l2_duplicate import audit_l2
from leakaudit.audits.l3_group import audit_l3
from leakaudit.audits.structural import audit_structural_split


def _registry(rows, group_type):
    df = pd.DataFrame(rows, columns=["image_uid", "group_id"])
    df["group_type"] = group_type
    return df


def test_clean_split_reports_clean_with_no_violations():
    registry = _registry(
        [["u1", "g1"], ["u2", "g1"], ["u3", "g2"], ["u4", "g2"]], group_type="subject"
    )
    split = pd.Series(
        {"u1": "train", "u2": "train", "u3": "test", "u4": "test"}
    )

    result = audit_structural_split(registry, split, "L3")

    assert result.verdict == "clean"
    assert result.n_violating_groups == 0
    assert result.n_violating_records == 0
    assert result.n_groups == 2


def test_leaky_split_reports_leaky_with_correct_violation_counts():
    registry = _registry(
        [["u1", "g1"], ["u2", "g1"], ["u3", "g2"], ["u4", "g2"]], group_type="subject"
    )
    split = pd.Series(
        {"u1": "train", "u2": "test", "u3": "test", "u4": "test"}  # g1 crosses
    )

    result = audit_structural_split(registry, split, "L3")

    assert result.verdict == "leaky"
    assert result.n_violating_groups == 1
    assert result.n_violating_records == 2
    assert result.violating_group_ids == ("g1",)


def test_mismatched_group_type_is_undecidable():
    registry = _registry([["u1", "g1"], ["u2", "g1"]], group_type="content_duplicate")
    split = pd.Series({"u1": "train", "u2": "test"})

    result = audit_structural_split(registry, split, "L3")  # asking for subject leakage

    assert result.verdict == "undecidable"
    assert result.n_violating_groups == 0


def test_matched_group_type_is_decidable():
    registry = _registry([["u1", "g1"], ["u2", "g1"]], group_type="content_duplicate")
    split = pd.Series({"u1": "train", "u2": "test"})

    result = audit_structural_split(registry, split, "L2")

    assert result.verdict == "leaky"


def test_empty_registry_is_undecidable_not_vacuously_clean():
    registry = _registry([], group_type="subject")
    split = pd.Series(dtype=object)

    result = audit_structural_split(registry, split, "L3")

    assert result.verdict == "undecidable"
    assert result.n_records == 0


def test_raises_on_null_group_id_rather_than_silently_dropping_the_record():
    # pandas groupby() silently drops NaN keys -- without an explicit guard,
    # a record with a null group_id could cross the split and never be
    # flagged as a violation. This must fail loudly instead.
    registry = pd.DataFrame(
        {
            "image_uid": ["u1", "u2"],
            "group_id": ["g1", None],
            "group_type": ["subject", "subject"],
        }
    )
    split = pd.Series({"u1": "train", "u2": "test"})

    with pytest.raises(ValueError, match="null group_id"):
        audit_structural_split(registry, split, "L3")


def test_raises_on_heterogeneous_group_type_rather_than_trusting_row_zero():
    # A registry mixing group_type values (e.g. two datasets' registries
    # concatenated) must not have its verdict decided by whichever type
    # happens to be in row 0.
    registry = pd.DataFrame(
        {
            "image_uid": ["u1", "u2"],
            "group_id": ["g1", "g2"],
            "group_type": ["subject", "content_duplicate"],
        }
    )
    split = pd.Series({"u1": "train", "u2": "test"})

    with pytest.raises(ValueError, match="more than one group_type"):
        audit_structural_split(registry, split, "L3")


def test_unknown_leakage_type_raises():
    registry = _registry([["u1", "g1"]], group_type="subject")
    split = pd.Series({"u1": "train"})

    with pytest.raises(ValueError):
        audit_structural_split(registry, split, "L99")


def test_raises_when_split_is_missing_a_registry_record():
    registry = _registry([["u1", "g1"], ["u2", "g1"]], group_type="subject")
    split = pd.Series({"u1": "train"})  # u2 missing

    with pytest.raises(ValueError, match="no fold assignment"):
        audit_structural_split(registry, split, "L3")


def test_l2_wrapper_delegates_with_l2_leakage_type():
    registry = _registry([["u1", "g1"], ["u2", "g1"]], group_type="content_duplicate")
    split = pd.Series({"u1": "train", "u2": "test"})

    result = audit_l2(registry, split)

    assert result.leakage_type == "L2"
    assert result.verdict == "leaky"


def test_l3_wrapper_delegates_with_l3_leakage_type():
    registry = _registry([["u1", "g1"], ["u2", "g1"]], group_type="subject")
    split = pd.Series({"u1": "train", "u2": "test"})

    result = audit_l3(registry, split)

    assert result.leakage_type == "L3"
    assert result.verdict == "leaky"
