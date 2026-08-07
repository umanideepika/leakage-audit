import pandas as pd
import pytest

from leakaudit.baselines.exact_duplicate_only import audit_exact_duplicate_only


def test_detects_a_leak_when_exact_duplicates_cross_the_split():
    registry = pd.DataFrame(
        {
            "image_uid": ["u1", "u2", "u3"],
            "group_id": ["g1", "g1", "g2"],
            "group_type": "content_duplicate",
            "exact_cluster_id": ["e1", "e1", None],
        }
    )
    split = pd.Series({"u1": "train", "u2": "test", "u3": "train"})  # e1 crosses

    result = audit_exact_duplicate_only(registry, split, "L2")

    assert result.verdict == "leaky"


def test_misses_a_near_duplicate_only_leak_the_real_detector_would_catch():
    # u1/u2 share a near-duplicate group_id (LeakAudit's own detector would
    # flag this) but have DIFFERENT exact_cluster_id values (not
    # byte-identical) -- this baseline must be blind to it. That gap is the
    # entire point of comparing against it.
    registry = pd.DataFrame(
        {
            "image_uid": ["u1", "u2"],
            "group_id": ["g1", "g1"],  # same near-dup cluster
            "group_type": "content_duplicate",
            "exact_cluster_id": ["e1", "e2"],  # different exact-hash clusters
        }
    )
    split = pd.Series({"u1": "train", "u2": "test"})

    result = audit_exact_duplicate_only(registry, split, "L2")

    assert result.verdict == "clean"  # misses it -- unlike audit_structural_split, which would catch this


def test_undecidable_for_l3():
    registry = pd.DataFrame(
        {
            "image_uid": ["u1", "u2"],
            "group_id": ["g1", "g1"],
            "group_type": "subject",
            "exact_cluster_id": ["e1", "e1"],
        }
    )
    split = pd.Series({"u1": "train", "u2": "test"})

    result = audit_exact_duplicate_only(registry, split, "L3")

    assert result.verdict == "undecidable"


def test_raises_when_exact_cluster_id_column_is_missing():
    registry = pd.DataFrame({"image_uid": ["u1"], "group_id": ["g1"], "group_type": "content_duplicate"})
    split = pd.Series({"u1": "train"})

    with pytest.raises(ValueError, match="exact_cluster_id"):
        audit_exact_duplicate_only(registry, split, "L2")


def test_records_with_no_exact_cluster_never_trigger_a_false_leak():
    registry = pd.DataFrame(
        {
            "image_uid": ["u1", "u2", "u3", "u4"],
            "group_id": ["g1", "g2", "g3", "g4"],
            "group_type": "content_duplicate",
            "exact_cluster_id": [None, None, None, None],
        }
    )
    split = pd.Series({"u1": "train", "u2": "test", "u3": "train", "u4": "test"})

    result = audit_exact_duplicate_only(registry, split, "L2")

    assert result.verdict == "clean"
