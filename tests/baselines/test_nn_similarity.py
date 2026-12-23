import numpy as np
import pandas as pd
import pytest

from leakaudit.baselines.nn_similarity import (
    calibrate_threshold,
    fold_array,
    nearest_train_similarity,
    nn_similarity_verdict,
    split_statistic,
)
from leakaudit.baselines.run_nn_similarity_kaggle import evaluate, summarize


def _unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _subject_embeddings(n_subjects=40, per=6, noise=0.05, seed=0):
    """Each subject is a random centre and its records are the centre plus small noise
    (adjacent slices). Different subjects are far apart.
    """
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n_subjects, 32))
    emb = np.repeat(centres, per, axis=0) + noise * rng.normal(size=(n_subjects * per, 32))
    uids = [f"s{s}_{k}" for s in range(n_subjects) for k in range(per)]
    registry = pd.DataFrame({"image_uid": uids, "group_id": [u.split("_")[0] for u in uids],
                             "group_type": "subject"})
    return registry, _unit(emb)


def test_nearest_train_similarity_hand_case():
    emb = _unit(np.array([[1, 0], [0, 1], [1, 0.1], [0.1, 1.0]], dtype=float))
    sim = nearest_train_similarity(emb, np.array(["train", "train", "test", "test"]))
    assert sim.shape == (2,) and (sim > 0.99).all()
    with pytest.raises(ValueError, match="both train and test"):
        nearest_train_similarity(emb, np.array(["train"] * 4))


def test_calibration_and_verdict():
    assert calibrate_threshold([0.1, 0.2, 0.3, 0.4, 0.5], quantile=1.0) == 0.5
    with pytest.raises(ValueError, match="at least 5"):
        calibrate_threshold([0.1, 0.2])
    assert nn_similarity_verdict(0.6, 0.5) == "leaky" and nn_similarity_verdict(0.4, 0.5) == "clean"


def test_fold_array_alignment_and_missing():
    s = pd.Series({"b": "test", "a": "train"})
    assert fold_array(s, ["a", "b"]).tolist() == ["train", "test"]
    with pytest.raises(ValueError, match="no fold"):
        fold_array(s, ["a", "c"])


def test_leaky_split_has_higher_statistic_than_clean():
    registry, emb = _subject_embeddings()
    uids = registry["image_uid"].tolist()
    clean = registry.assign(fold=np.where(registry["group_id"].isin([f"s{i}" for i in range(8)]), "test", "train"))
    leaky = registry.assign(fold=np.where(registry["image_uid"].str.endswith("_0"), "test", "train"))
    assert split_statistic(emb, fold_array(leaky.set_index("image_uid")["fold"], uids)) > \
        split_statistic(emb, fold_array(clean.set_index("image_uid")["fold"], uids)) + 0.3


def test_evaluate_detects_injected_and_random_leakage_on_separable_subjects():
    registry, emb = _subject_embeddings()
    cfg = {"test_fraction": 0.2, "calibration_seeds": list(range(10)), "calibration_quantile": 0.95,
           "evaluation_seeds": list(range(100, 106)), "severities": [0.5, 1.0]}
    trials, calibration = evaluate(registry, emb, cfg)
    s = summarize(trials)
    leaky = s[(s["split_kind"] == "injected") & (s["arm"] == "leaky")]
    assert (leaky["nn_flag_rate"] == 1.0).all() and (leaky["structural_flag_rate"] == 1.0).all()
    clean = s[(s["split_kind"] == "injected") & (s["arm"] == "clean")]
    assert (clean["structural_flag_rate"] == 0.0).all() and (clean["nn_flag_rate"] <= 0.5).all()
    assert s.loc[s["split_kind"] == "random", "nn_flag_rate"].item() == 1.0
    assert calibration["n_calibration_splits"] == 10


def test_folder_evaluate_flags_shipped_split_with_cross_split_near_copies():
    from leakaudit.baselines.run_nn_similarity_folder import evaluate

    registry, emb = _subject_embeddings(n_subjects=50, per=4)
    # shipped split leaks: one record of each of 10 groups in test, rest in train
    test_ids = {f"s{s}_0" for s in range(40, 50)} | {f"s{s}_{k}" for s in range(10) for k in range(4)}
    meta = pd.DataFrame({"image_uid": registry["image_uid"], "near_group": registry["group_id"],
                         "split": np.where(registry["image_uid"].isin(test_ids), "test", "train")})
    r = evaluate(meta, emb, seeds=list(range(10)))
    assert r["shipped_percentile_vs_calibration"] == 1.0 and r["shipped_verdict"] == "leaky"
    assert r["random_flag_rate"] == 1.0
    with pytest.raises(ValueError, match="train/test only"):
        evaluate(meta.assign(split="val"), emb, seeds=list(range(10)))
