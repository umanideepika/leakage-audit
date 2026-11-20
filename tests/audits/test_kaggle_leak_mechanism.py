import numpy as np
import pandas as pd

from leakaudit.audits.kaggle_leak_mechanism import classify_test_images, slice_keys


def _inputs():
    assignments = pd.DataFrame({
        "image_uid": ["o1", "o2", "a1", "p1", "p2", "u1"],
        "subject_id": ["S1", "S1", "S1", "S1", "S1", np.nan],
        "subject_source": ["direct", "direct", "augmented_match", "propagated", "propagated", "unresolved"],
    })
    crosslink = pd.DataFrame({"image_uid": ["o1", "o2"], "linked": [True, True], "matched_slice_z": [80, 81]})
    augmented = pd.DataFrame({"image_uid": ["a1", "u1"], "matched_original_uid": ["o2", "o1"], "linked": [True, False]})
    pairs = pd.DataFrame({  # p1 touches only o1 -> slice 80; p2 touches o1 and o2 -> ambiguous
        "image_uid_a": ["p1", "p2", "o2"], "image_uid_b": ["o1", "o1", "p2"], "passes_confirmation": [True, True, True],
    })
    return assignments, crosslink, augmented, pairs


def test_slice_keys_follow_crosslink_original_and_unambiguous_neighbours():
    key = slice_keys(*_inputs())
    assert key["o1"] == "S1@80" and key["o2"] == "S1@81"
    assert key["a1"] == "S1@81"  # augmented copy inherits its matched original's slice
    assert key["p1"] == "S1@80"
    assert pd.isna(key["p2"])  # neighbours on two slices: unknown
    assert pd.isna(key["u1"])  # unresolved image: no key


def test_classify_test_images_separates_same_slice_from_other_slice():
    subject = pd.Series({"o1": "S1", "o2": "S1", "a1": "S1", "p2": "S1", "x1": "S2"})
    key = pd.Series({"o1": "S1@80", "o2": "S1@81", "a1": "S1@81", "p2": np.nan, "x1": "S2@90"})
    split = pd.Series({"o1": "train", "o2": "test", "a1": "test", "p2": "test", "x1": "test"})
    cats = classify_test_images(subject, key, split)
    assert cats["o2"] == "other_slice_only"  # only slice 80 of S1 is in train
    assert cats["a1"] == "other_slice_only"
    assert cats["p2"] == "slice_unknown"
    assert cats["x1"] == "not_in_train"
    split2 = split.copy()
    split2["o2"] = "train"
    assert classify_test_images(subject, key, split2)["a1"] == "same_slice"
