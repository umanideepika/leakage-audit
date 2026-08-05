import pandas as pd
import pytest

from leakaudit.audits.structural import audit_structural_split
from leakaudit.injection.arms import construct_arms
from leakaudit.injection.l2_injection import inject_l2_arms
from leakaudit.injection.l3_injection import inject_l3_arms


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


def test_clean_arm_is_always_clean_under_the_m2_detector():
    registry = _subject_registry()
    arms = construct_arms(registry, "L3", severity=0.8, seed=0, test_fraction=0.2)

    result = audit_structural_split(registry, arms.clean_arm.fold, "L3")
    assert result.verdict == "clean"


def test_leaky_arm_at_high_severity_is_leaky_under_the_m2_detector():
    registry = _subject_registry()
    arms = construct_arms(registry, "L3", severity=0.8, seed=0, test_fraction=0.2)

    result = audit_structural_split(registry, arms.leaky_arm.fold, "L3")
    assert result.verdict == "leaky"


def test_leaky_arm_at_zero_severity_matches_the_clean_arm_verdict():
    # methodology §6.4's self-test at the arm level: severity 0 means the two
    # arms' split PROCEDURE is identical, so their verdicts must agree.
    registry = _subject_registry()
    arms = construct_arms(registry, "L3", severity=0.0, seed=0, test_fraction=0.2)

    clean_result = audit_structural_split(registry, arms.clean_arm.fold, "L3")
    leaky_result = audit_structural_split(registry, arms.leaky_arm.fold, "L3")
    assert clean_result.verdict == leaky_result.verdict == "clean"


def test_same_seed_produces_an_identical_clean_arm_regardless_of_requested_severity():
    registry = _subject_registry()
    arms_a = construct_arms(registry, "L3", severity=0.2, seed=5, test_fraction=0.2)
    arms_b = construct_arms(registry, "L3", severity=0.9, seed=5, test_fraction=0.2)

    assert arms_a.clean_arm.fold.sort_index().equals(arms_b.clean_arm.fold.sort_index())


def test_raises_on_mismatched_group_type():
    registry = _content_duplicate_registry()
    with pytest.raises(ValueError, match="cannot construct L3 arms"):
        construct_arms(registry, "L3", severity=0.5, seed=0, test_fraction=0.2)


def test_raises_on_unknown_leakage_type():
    registry = _subject_registry()
    with pytest.raises(ValueError, match="unknown leakage_type"):
        construct_arms(registry, "L99", severity=0.5, seed=0, test_fraction=0.2)


def test_raises_on_empty_registry():
    registry = pd.DataFrame({"image_uid": [], "group_id": [], "group_type": []})
    with pytest.raises(ValueError, match="cannot construct L3 arms"):
        construct_arms(registry, "L3", severity=0.5, seed=0, test_fraction=0.2)


def test_l2_wrapper_delegates_to_l2():
    registry = _content_duplicate_registry()
    arms = inject_l2_arms(registry, severity=0.5, seed=0, test_fraction=0.2)
    assert arms.leakage_type == "L2"


def test_l3_wrapper_delegates_to_l3():
    registry = _subject_registry()
    arms = inject_l3_arms(registry, severity=0.5, seed=0, test_fraction=0.2)
    assert arms.leakage_type == "L3"
