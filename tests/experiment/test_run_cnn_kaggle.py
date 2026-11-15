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
