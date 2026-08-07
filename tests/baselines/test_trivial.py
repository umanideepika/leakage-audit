import pandas as pd

from leakaudit.baselines.trivial import audit_always_clean, audit_always_leaky


def _registry(group_type="subject"):
    return pd.DataFrame(
        {
            "image_uid": ["u1", "u2", "u3", "u4"],
            "group_id": ["g1", "g1", "g2", "g2"],
            "group_type": group_type,
        }
    )


def test_always_clean_ignores_a_genuinely_leaky_split():
    registry = _registry()
    leaky_split = pd.Series({"u1": "train", "u2": "test", "u3": "train", "u4": "train"})  # g1 crosses

    result = audit_always_clean(registry, leaky_split, "L3")

    assert result.verdict == "clean"


def test_always_leaky_ignores_a_genuinely_clean_split():
    registry = _registry()
    clean_split = pd.Series({"u1": "train", "u2": "train", "u3": "test", "u4": "test"})  # no group crosses

    result = audit_always_leaky(registry, clean_split, "L3")

    assert result.verdict == "leaky"


def test_always_clean_is_undecidable_on_mismatched_group_type():
    registry = _registry(group_type="content_duplicate")
    split = pd.Series({"u1": "train", "u2": "test", "u3": "train", "u4": "test"})

    result = audit_always_clean(registry, split, "L3")

    assert result.verdict == "undecidable"


def test_always_leaky_is_undecidable_on_mismatched_group_type():
    registry = _registry(group_type="content_duplicate")
    split = pd.Series({"u1": "train", "u2": "test", "u3": "train", "u4": "test"})

    result = audit_always_leaky(registry, split, "L3")

    assert result.verdict == "undecidable"


def test_always_clean_is_undecidable_on_empty_registry():
    registry = pd.DataFrame({"image_uid": [], "group_id": [], "group_type": []})
    result = audit_always_clean(registry, pd.Series(dtype=object), "L3")
    assert result.verdict == "undecidable"
