import pandas as pd
import pytest

from leakaudit.audits.kaggle_subject_leakage import leakage_severity, run_trials, summarize
from leakaudit.identity.registry import build_kaggle_subject_identity


def _inventory(n):
    return pd.DataFrame({"image_uid": [f"u{i}" for i in range(n)], "dataset_digest": "d"})


def test_subject_registry_uses_subjects_and_singletons_for_unresolved():
    inv = _inventory(4)
    assignments = pd.DataFrame({"image_uid": ["u0", "u1", "u2"], "subject_id": ["S1", "S1", None]})
    reg = build_kaggle_subject_identity(assignments, inv, "kaggle").set_index("image_uid")
    assert (reg["group_type"] == "subject").all()
    assert reg.loc["u0", "group_id"] == reg.loc["u1", "group_id"] == "S1"
    assert reg.loc["u2", "group_id"] == "u2" and reg.loc["u3", "group_id"] == "u3"  # unresolved -> own singleton
    assert reg.loc["u0", "group_size"] == 2 and reg.loc["u2", "is_singleton"]
    with pytest.raises(ValueError, match="one row per image_uid"):
        build_kaggle_subject_identity(pd.concat([assignments, assignments]), inv, "kaggle")


def _registry_and_resolved(n_subjects=10, per_subject=8, n_unresolved=20):
    rows = [(f"s{s}_{k}", f"S{s}") for s in range(n_subjects) for k in range(per_subject)]
    rows += [(f"x{i}", None) for i in range(n_unresolved)]
    assignments = pd.DataFrame(rows, columns=["image_uid", "subject_id"])
    inv = pd.DataFrame({"image_uid": assignments["image_uid"], "dataset_digest": "d"})
    reg = build_kaggle_subject_identity(assignments, inv, "kaggle")
    resolved = pd.Series((reg["group_id"] != reg["image_uid"]).to_numpy(), index=reg["image_uid"].to_numpy())
    return reg, resolved


def test_leakage_severity_hand_computed():
    reg, resolved = _registry_and_resolved(n_subjects=2, per_subject=2, n_unresolved=2)
    # S0: one image each side (leaks); S1 both in train; x0 test (singleton, never leaks)
    split = pd.Series({"s0_0": "train", "s0_1": "test", "s1_0": "train", "s1_1": "train", "x0": "test", "x1": "train"})
    m = leakage_severity(reg, split, resolved)
    assert m["n_test"] == 2 and m["test_leak_fraction"] == 0.5
    assert m["n_resolved_test"] == 1 and m["resolved_test_leak_fraction"] == 1.0
    assert (m["n_subjects"], m["subjects_in_both"]) == (2, 1)


def test_leakage_severity_requires_full_coverage():
    reg, resolved = _registry_and_resolved(2, 2, 0)
    with pytest.raises(ValueError, match="cover every"):
        leakage_severity(reg, pd.Series({"s0_0": "train"}), resolved)


def test_random_split_leaks_and_grouped_split_is_clean():
    reg, resolved = _registry_and_resolved()
    trials = run_trials(reg, resolved, seeds=[0, 1, 2], test_fraction=0.2, scope="toy")
    random_arm = trials[trials["split_family"] == "random"]
    grouped_arm = trials[trials["split_family"] == "grouped"]
    assert (random_arm["verdict"] == "leaky").all()
    assert (random_arm["resolved_test_leak_fraction"] > 0.9).all()  # 8 slices/subject: almost surely both sides
    assert (grouped_arm["verdict"] == "clean").all()
    assert (grouped_arm["test_leak_fraction"] == 0).all() and (grouped_arm["subjects_in_both"] == 0).all()

    summary = summarize(trials).set_index("split_family")
    assert summary.loc["grouped", "n_leaky"] == 0 and summary.loc["random", "n_leaky"] == 3
