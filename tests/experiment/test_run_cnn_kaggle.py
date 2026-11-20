import numpy as np
import pandas as pd
import pytest

from leakaudit.experiment.run_cnn_kaggle import (
    _summarize,
    mcnemar_exact,
    scores,
    stratified_subject_holdout,
    subject_random_labels,
)


def _subject_class():
    classes = ["Non"] * 100 + ["VM"] * 70 + ["Mild"] * 28 + ["Mod"] * 2
    return pd.Series(classes, index=[f"S{i:03d}" for i in range(200)])


def test_holdout_is_stratified_and_keeps_every_class_on_both_sides():
    sc = _subject_class()
    held = stratified_subject_holdout(sc, 0.2, seed=0)
    counts = sc[sorted(held)].value_counts().to_dict()
    assert counts == {"Non": 20, "VM": 14, "Mild": 6, "Mod": 1}
    assert set(sc[~sc.index.isin(held)]) == {"Non", "VM", "Mild", "Mod"}
    assert held == stratified_subject_holdout(sc, 0.2, seed=0)


def test_subject_random_labels_permute_subject_labels():
    sc = _subject_class()
    shuffled = subject_random_labels(sc, seed=1)
    assert sorted(shuffled) == sorted(sc)  # same class frequencies
    assert (shuffled != sc).mean() > 0.3
    assert shuffled.equals(subject_random_labels(sc, seed=1))


def test_mcnemar_exact():
    a = np.array([True] * 10 + [False] * 2)
    b = np.array([False] * 8 + [True] * 2 + [True] * 2)
    r = mcnemar_exact(a, b)
    assert (r["mcnemar_a_only"], r["mcnemar_b_only"]) == (8, 2)
    assert 0.1 < r["mcnemar_p"] < 0.12  # two-sided binomial(8 of 10)
    assert mcnemar_exact(a, a)["mcnemar_p"] == 1.0


def test_scores_handles_missing_classes_in_y_true():
    classes = np.array(["A", "B", "C"])
    proba = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.6, 0.3, 0.1]])
    s = scores(np.array(["A", "B", "A"]), proba, classes)
    assert s["acc"] == 1.0 and s["macro_auroc"] == 1.0
    assert np.isnan(scores(np.array(["A", "A", "A"]), proba, classes)["macro_auroc"])


def test_summarize_computes_paired_deltas():
    rows = []
    for seed in range(3):
        rows.append({"label_mode": "true", "seed": seed, "arm": "leak", "R_acc": 0.99, "T_acc": 0.70,
                     "R_macro_auroc": 1.0, "T_macro_auroc": 0.8})
        rows.append({"label_mode": "true", "seed": seed, "arm": "clean", "R_acc": 0.72, "T_acc": 0.71,
                     "R_macro_auroc": 0.85, "T_macro_auroc": 0.82})
    s = _summarize(pd.DataFrame(rows), bootstrap_seed=0).iloc[0]
    assert s["delta_inf_acc"] == pytest.approx((0.99 - 0.70) - (0.72 - 0.71))
    assert s["delta_tot_acc"] == pytest.approx(0.99 - 0.72)
    assert s["delta_deg_acc"] == pytest.approx(0.01)


def test_subject_level_summary_from_prediction_files(tmp_path):
    from leakaudit.experiment.run_cnn_kaggle import subject_level_summary

    pred_dir = tmp_path / "predictions"
    pred_dir.mkdir()
    rng = np.random.default_rng(0)
    for seed in range(3):
        for arm in ("leak", "clean"):
            for target, subjects in (("R", [f"W{i}" for i in range(12)]), ("T", [f"H{i}" for i in range(8)])):
                rows = []
                for s in subjects:
                    for _ in range(4):
                        y = "A" if int(s[1:]) % 2 else "B"
                        right = rng.random() < (0.98 if (arm == "leak" and target == "R") else 0.7)
                        p_a = 0.9 if (y == "A") == right else 0.1
                        rows.append({"p_A": p_a, "p_B": 1 - p_a, "subject_id": s, "y_true": y})
                pd.DataFrame(rows).assign(target=target, arm=arm, seed=seed, label_mode="true").to_csv(
                    pred_dir / f"true_seed{seed}_{arm}_{target}.csv", index=False)
    out = subject_level_summary(tmp_path, n_resamples=300).set_index("label_mode")
    assert out.loc["true", "n_subjects"] == 20 and out.loc["true", "n_seeds"] == 3
    assert out.loc["true", "group_delta_inf_lo"] > 0
    assert (tmp_path / "metrics" / "summary_subject_level.csv").is_file()
    with pytest.raises(FileNotFoundError):
        subject_level_summary(tmp_path / "nothing")


def test_scores_treats_class_unseen_in_training_as_zero_probability():
    classes = np.array(["A", "B"])
    proba = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]])
    s = scores(np.array(["A", "B", "ModerateDemented"]), proba, classes)
    assert s["acc"] == pytest.approx(2 / 3)
    assert np.isfinite(s["macro_auroc"])


def test_write_table_from_metrics(tmp_path):
    from leakaudit.experiment.run_cnn_kaggle import write_table

    (tmp_path / "metrics").mkdir()
    (tmp_path / "predictions").mkdir()
    rows = []
    for mode in ("true", "subject_random"):
        for seed in (0, 1):
            for arm, r in (("leak", 0.95), ("clean", 0.55)):
                rows.append({"label_mode": mode, "seed": seed, "arm": arm, "R_acc": r, "T_acc": 0.5,
                             "R_macro_auroc": r, "T_macro_auroc": 0.6})
    pd.DataFrame(rows).to_csv(tmp_path / "metrics" / "trials.csv", index=False)
    pd.DataFrame([{"label_mode": m, "delta_inf_acc": 0.4, "group_delta_inf_lo": 0.3, "group_delta_inf_hi": 0.5}
                  for m in ("true", "subject_random")]).to_csv(tmp_path / "metrics" / "summary_subject_level.csv", index=False)
    pd.DataFrame({"y_true": ["A", "A", "B"]}).to_csv(tmp_path / "predictions" / "true_seed0_leak_T.csv", index=False)
    (tmp_path / "metrics" / "heldout_subjects.json").write_text('["S1", "S2", "S3"]')
    tex = write_table(tmp_path).read_text()
    assert "T: 3 subjects never trained on" in tex
    assert "0.400 [0.300, 0.500]" in tex and "Majority-class accuracy on T: 0.667" in tex
    assert tex.count("\\\\") >= 5


def test_write_table_custom_file_model_and_corpus(tmp_path):
    from leakaudit.experiment.run_cnn_kaggle import write_table

    (tmp_path / "metrics").mkdir()
    (tmp_path / "predictions").mkdir()
    pd.DataFrame([{"label_mode": "true", "seed": 0, "arm": a, "R_acc": 0.9, "T_acc": 0.5, "R_macro_auroc": 0.9,
                   "T_macro_auroc": 0.6} for a in ("leak", "clean")]).to_csv(tmp_path / "metrics" / "trials.csv", index=False)
    pd.DataFrame([{"label_mode": "true", "delta_inf_acc": 0.4, "group_delta_inf_lo": 0.3, "group_delta_inf_hi": 0.5}]).to_csv(
        tmp_path / "metrics" / "summary_subject_level.csv", index=False)
    pd.DataFrame({"y_true": ["A", "B"]}).to_csv(tmp_path / "predictions" / "true_seed0_leak_T.csv", index=False)
    (tmp_path / "metrics" / "heldout_subjects.json").write_text('["S1"]')
    path = write_table(tmp_path, table_file="t.tex", model_name="EfficientNet-B0", corpus_desc="the full corpus",
                       label="tab:x", split_unit="image")
    tex = path.read_text()
    assert path.name == "t.tex"
    assert "EfficientNet-B0 on the full corpus: naive image-level split" in tex and r"\label{tab:x}" in tex
    assert "Subject-level random labels" not in tex  # true-labels-only run


def test_load_full_corpus_excludes_unresolved_and_label_conflicts(tmp_path, monkeypatch):
    from PIL import Image

    from leakaudit.experiment import run_cnn_kaggle as m

    raw, proc = tmp_path / "raw", tmp_path / "proc"
    (raw / "A").mkdir(parents=True)
    proc.mkdir()
    rows = [  # uid, kind, label, subject, size
        ("o1", "named", "A", "S1", (176, 208)), ("c1", "uuid", "A", "S1", (180, 180)),
        ("c2", "uuid", "B", "S1", (200, 190)),  # label conflicts with S1's originals
        ("c3", "uuid", "A", None, (180, 180)),  # unresolved
    ]
    for uid, _, _, _, size in rows:
        Image.new("L", size, 100).save(raw / "A" / f"{uid}.jpg")
    pd.DataFrame([{"image_uid": u, "relative_path": f"A/{u}.jpg", "class_label": c, "filename_kind": k, "decodable": True,
                   "width": sz[0], "height": sz[1]} for u, k, c, _, sz in rows]).to_csv(proc / "inventory.csv", index=False)
    pd.DataFrame([{"image_uid": u, "subject_id": s} for u, _, _, s, _ in rows]).to_csv(proc / "subject_assignments.csv", index=False)
    monkeypatch.setattr(m, "load_yaml", lambda path: {"raw_dir": str(raw), "processed_dir": str(proc)})
    monkeypatch.setattr(m, "resolve", lambda p, root: __import__("pathlib").Path(p))
    meta, images, counts = m.load_full_corpus(tmp_path, ["named"], (176, 208))
    assert meta["image_uid"].tolist() == ["c1", "o1"]
    assert meta.set_index("image_uid")["is_original"].to_dict() == {"c1": False, "o1": True}
    assert images.shape == (2, 208, 176) and images.dtype == np.uint8
    assert counts == {"n_corpus": 4, "n_unresolved_excluded": 1, "n_resized": 1, "n_label_conflict_excluded": 1}


def test_run_resumes_finished_trials_without_refitting(tmp_path, monkeypatch):
    """A second run reuses per-trial checkpoints instead of training again."""
    import leakaudit.experiment.run_cnn_kaggle as m

    classes = np.array(["A", "B"])
    subjects = [f"s{i}" for i in range(20)]
    meta = pd.DataFrame({
        "image_uid": [f"u{i:03d}" for i in range(80)],
        "subject_id": [subjects[i // 4] for i in range(80)],
        "class_label": [classes[(i // 4) % 2] for i in range(80)],
    })
    images = np.zeros((80, 4, 4), dtype=np.uint8)
    cfg = {"experiment_id": "exp", "corpus": "originals", "original_filename_kinds": ["named"],
           "holdout_fraction": 0.2, "holdout_seed": 0, "test_fraction": 0.25, "seeds": [0, 1],
           "random_label_control": False, "bootstrap_seed": 0, "cnn": {}}
    fits = []

    class FakeCNN:
        def __init__(self, seed, **kw):
            self.seed = seed

        def fit(self, X, y):
            fits.append(self.seed)
            self.classes_ = classes
            self.train_losses_ = [0.5]
            return self

        def predict_proba(self, X):
            return np.tile([0.7, 0.3], (len(X), 1))

    monkeypatch.setattr(m, "load_yaml", lambda path: cfg)
    monkeypatch.setattr(m, "load_originals", lambda root, kinds: (meta.copy(), images))
    monkeypatch.setattr(m, "CNNClassifier", FakeCNN)
    monkeypatch.setattr(m, "resolve", lambda p, root: tmp_path / p)

    first = m.run(tmp_path, tmp_path / "cfg.yaml")
    assert len(fits) == 4  # 2 seeds x 2 arms
    assert len(list((tmp_path / "outputs/exp/trials").glob("*.json"))) == 4
    trials_first = pd.read_csv(tmp_path / "outputs/exp/metrics/trials.csv")

    second = m.run(tmp_path, tmp_path / "cfg.yaml")
    assert len(fits) == 4  # nothing refitted
    trials_second = pd.read_csv(tmp_path / "outputs/exp/metrics/trials.csv")
    pd.testing.assert_frame_equal(trials_first, trials_second)
    pd.testing.assert_frame_equal(first, second)


def test_slice_arm_keeps_every_slice_group_on_one_side():
    from leakaudit.experiment.run_cnn_kaggle import _arm_split

    n = 400
    uids = pd.Series([f"u{i:03d}" for i in range(n)])
    subjects = pd.Series([f"s{i % 20}" for i in range(n)])
    slices = pd.Series([f"s{i % 20}@{(i // 20) % 5}" for i in range(n)])  # 5 slices per subject, 4 copies each
    cls = pd.Series([["A", "B"][(i % 20) % 2] for i in range(n)])
    fold = _arm_split("slice", uids, subjects, slices, cls, seed=0, fraction=0.2)
    sides = pd.DataFrame({"slice": slices.to_numpy(), "fold": fold.reindex(uids).to_numpy()})
    assert (sides.groupby("slice")["fold"].nunique() == 1).all()
    by_subject = pd.DataFrame({"s": subjects.to_numpy(), "fold": sides["fold"]}).groupby("s")["fold"].nunique()
    assert (by_subject > 1).any()  # patients do cross: that is the point of this arm


def test_decomposition_components_sum_to_total():
    from leakaudit.experiment.leak_decomposition import decompose

    rng = np.random.default_rng(0)

    def arm(p_r, p_t):
        rows = []
        for seed in range(3):
            for target, p in (("R", p_r), ("T", p_t)):
                for g in range(30):
                    for _ in range(4):
                        rows.append({"seed": seed, "arm": "x", "target": target, "group_id": f"g{g}",
                                     "correct": rng.random() < p})
        return pd.DataFrame(rows)

    leak, slice_, clean = arm(0.95, 0.55), arm(0.75, 0.55), arm(0.55, 0.53)
    dec = decompose(leak, slice_, clean, n_resamples=200).set_index("component")
    total = dec.loc["total (leak vs clean)", "delta_inf"]
    parts = dec.loc["copies (leak vs slice)", "delta_inf"] + dec.loc["patient (slice vs clean)", "delta_inf"]
    assert total == pytest.approx(parts, abs=1e-9)


def test_run_with_validation_draws_val_inside_train_at_the_arm_unit(tmp_path, monkeypatch):
    import leakaudit.experiment.run_cnn_kaggle as m

    classes = np.array(["A", "B"])
    meta = pd.DataFrame({
        "image_uid": [f"u{i:03d}" for i in range(160)],
        "subject_id": [f"s{i // 4}" for i in range(160)],
        "class_label": [classes[(i // 4) % 2] for i in range(160)],
    })
    images = np.arange(160, dtype=np.uint8).reshape(160, 1, 1).repeat(4, 1).repeat(4, 2)
    cfg = {"experiment_id": "exp", "corpus": "originals", "original_filename_kinds": ["named"],
           "holdout_fraction": 0.2, "holdout_seed": 0, "test_fraction": 0.25, "seeds": [0],
           "random_label_control": False, "bootstrap_seed": 0, "cnn": {}, "validation": {"fraction": 0.2}}
    seen = {}

    class FakeCNN:
        def __init__(self, seed, **kw):
            pass

        def fit(self, X, y, val_images=None, val_labels=None):
            seen.setdefault("calls", []).append((X[:, 0, 0].copy(), val_images[:, 0, 0].copy()))
            self.classes_, self.train_losses_, self.best_epoch_ = classes, [0.5], 3
            return self

        def predict_proba(self, X):
            return np.tile([0.6, 0.4], (len(X), 1))

    monkeypatch.setattr(m, "load_yaml", lambda path: cfg)
    monkeypatch.setattr(m, "load_originals", lambda root, kinds: (meta.copy(), images))
    monkeypatch.setattr(m, "CNNClassifier", FakeCNN)
    monkeypatch.setattr(m, "resolve", lambda p, root: tmp_path / p)
    m.run(tmp_path, tmp_path / "cfg.yaml")

    subj = meta["subject_id"].to_numpy()
    (leak_tr, leak_va), (clean_tr, clean_va) = seen["calls"]
    for tr, va in ((leak_tr, leak_va), (clean_tr, clean_va)):
        assert len(va) > 0 and not set(tr) & set(va)
    # clean arm: validation subjects never appear in its fitting set
    assert not set(subj[clean_tr]) & set(subj[clean_va])
    trials = pd.read_csv(tmp_path / "outputs/exp/metrics/trials.csv")
    assert (trials["n_val"] > 0).all() and (trials["best_epoch"] == 3).all()
