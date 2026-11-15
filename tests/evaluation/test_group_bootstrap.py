import numpy as np
import pandas as pd
import pytest
from scipy.stats import bootstrap as scipy_bootstrap
from sklearn.metrics import roc_auc_score

from leakaudit.evaluation.estimator import compute_deltas
from leakaudit.evaluation.group_bootstrap import (
    _bca_interval,
    group_bootstrap_deltas,
    weighted_auroc,
)


# --------------------------------------------------------------------------
# weighted_auroc
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_weighted_auroc_matches_sklearn_including_ties(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=60)
    scores = rng.integers(0, 6, size=60) / 5.0  # coarse scores -> many ties
    weights = rng.integers(0, 4, size=60).astype(float)
    assert weighted_auroc(y, scores, weights) == pytest.approx(roc_auc_score(y, scores, sample_weight=weights))


def test_weighted_auroc_unit_weights_matches_plain_auroc():
    y = np.array([0, 0, 1, 1, 0, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8, 0.5, 0.5])
    assert weighted_auroc(y, s, np.ones(6)) == pytest.approx(roc_auc_score(y, s))


def test_weighted_auroc_is_nan_when_a_class_has_zero_weight():
    y = np.array([0, 1, 1])
    assert np.isnan(weighted_auroc(y, np.array([0.2, 0.5, 0.9]), np.array([0.0, 1.0, 2.0])))


# --------------------------------------------------------------------------
# BCa internals vs scipy
# --------------------------------------------------------------------------


def test_bca_interval_agrees_with_scipy_on_a_mean():
    rng = np.random.default_rng(7)
    data = rng.gamma(2.0, 1.0, size=40)  # skewed, so BCa differs from percentile
    n_resamples = 20000
    replicates = np.array([rng.choice(data, size=data.size).mean() for _ in range(n_resamples)])
    jackknife = np.array([np.delete(data, i).mean() for i in range(data.size)])
    lower, upper = _bca_interval(data.mean(), replicates, jackknife, 0.95)

    ref = scipy_bootstrap((data,), np.mean, confidence_level=0.95, method="BCa", n_resamples=n_resamples, random_state=1)
    tol = 0.05 * data.std()
    assert lower == pytest.approx(ref.confidence_interval.low, abs=tol)
    assert upper == pytest.approx(ref.confidence_interval.high, abs=tol)


def test_bca_interval_degenerates_to_point_for_constant_replicates():
    assert _bca_interval(0.3, np.full(100, 0.3), np.full(10, 0.3), 0.95) == (0.3, 0.3)


# --------------------------------------------------------------------------
# group_bootstrap_deltas
# --------------------------------------------------------------------------


def _synthetic_predictions(n_seeds=4, n_working=30, n_ref=20, leak_boost=0.15, seed=0, identical_arms=False):
    """Working-set subjects host R; disjoint D_ref subjects host T. Each
    subject contributes 3 records sharing one label. The leak arm's R scores
    are pushed toward the label (optimism), its T scores are not."""
    rng = np.random.default_rng(seed)
    subject_label = {f"w{i}": i % 2 for i in range(n_working)} | {f"r{i}": i % 2 for i in range(n_ref)}
    rows = []
    for s in range(n_seeds):
        for arm in ("clean", "leak"):
            for target, prefix, n in (("R", "w", n_working), ("T", "r", n_ref)):
                for i in range(n):
                    gid = f"{prefix}{i}"
                    y = subject_label[gid]
                    for _ in range(3):
                        base = 0.5 + 0.2 * (y - 0.5) + rng.normal(0, 0.2)
                        boost = leak_boost * (y - 0.5) if (arm == "leak" and target == "R" and not identical_arms) else 0.0
                        rows.append((s, arm, target, gid, y, base + boost))
    df = pd.DataFrame(rows, columns=["seed", "arm", "target", "group_id", "y_true", "y_score"])
    if identical_arms:
        clean = df[df["arm"] == "clean"]
        df = pd.concat([clean, clean.assign(arm="leak")], ignore_index=True)
    return df


def _point_deltas(preds):
    """Reference: per-seed AUROCs with unit weights through the existing
    estimator, then averaged."""
    cells = {}
    for (seed, arm, target), part in preds.groupby(["seed", "arm", "target"]):
        cells.setdefault(seed, {})[(arm, target)] = roc_auc_score(part["y_true"], part["y_score"])
    seeds = sorted(cells)
    d = compute_deltas(
        [cells[s][("leak", "R")] for s in seeds],
        [cells[s][("clean", "R")] for s in seeds],
        [cells[s][("leak", "T")] for s in seeds],
        [cells[s][("clean", "T")] for s in seeds],
    )
    return d.inf.mean(), d.deg.mean(), d.tot.mean()


def test_point_estimates_match_existing_estimator():
    preds = _synthetic_predictions()
    result = group_bootstrap_deltas(preds, n_resamples=200)
    for name, ref in zip(("inf", "deg", "tot"), _point_deltas(preds)):
        assert result.intervals[name].point_estimate == pytest.approx(ref)


def test_tot_identity_holds_for_every_replicate():
    result = group_bootstrap_deltas(_synthetic_predictions(), n_resamples=200)
    np.testing.assert_allclose(result.replicates["inf"] - result.replicates["deg"], result.replicates["tot"])


def test_identical_arms_give_exactly_zero_width_intervals():
    """Shared weights across arms: with identical predictions every
    replicate's delta is exactly 0, the group analogue of the rho=0 self-test."""
    result = group_bootstrap_deltas(_synthetic_predictions(identical_arms=True), n_resamples=200)
    for ci in result.intervals.values():
        assert ci.point_estimate == ci.lower == ci.upper == 0.0


def test_injected_optimism_is_detected_and_interval_brackets_estimate():
    result = group_bootstrap_deltas(_synthetic_predictions(leak_boost=0.4), n_resamples=1000)
    inf = result.intervals["inf"]
    assert inf.lower <= inf.point_estimate <= inf.upper
    assert inf.lower > 0
    assert result.n_groups == 50 and result.n_seeds == 4


def test_group_interval_is_wider_than_seed_only_interval_when_subjects_vary():
    """The point of this module: seed-only resampling understates
    uncertainty that comes from which subjects were sampled."""
    from leakaudit.evaluation.bootstrap import bca_confidence_interval

    preds = _synthetic_predictions(leak_boost=0.2, n_working=24, n_ref=16)
    group_ci = group_bootstrap_deltas(preds, n_resamples=1000).intervals["inf"]

    per_seed = []
    for seed, part in preds.groupby("seed"):
        auc = {k: roc_auc_score(g["y_true"], g["y_score"]) for k, g in part.groupby(["arm", "target"])}
        per_seed.append((auc[("leak", "R")] - auc[("leak", "T")]) - (auc[("clean", "R")] - auc[("clean", "T")]))
    seed_ci = bca_confidence_interval(np.array(per_seed), 0.95, seed=0, n_resamples=1000)
    assert (group_ci.upper - group_ci.lower) > (seed_ci.upper - seed_ci.lower)


def test_results_are_deterministic_given_seed():
    preds = _synthetic_predictions()
    a = group_bootstrap_deltas(preds, n_resamples=300, seed=5).intervals["inf"]
    b = group_bootstrap_deltas(preds, n_resamples=300, seed=5).intervals["inf"]
    assert a == b


def test_rejects_too_small_cohort():
    preds = _synthetic_predictions(n_working=2, n_ref=2, n_seeds=1)
    with pytest.raises(ValueError, match="replicates had every AUROC defined"):
        group_bootstrap_deltas(preds, n_resamples=200)


def test_rejects_missing_columns_and_cells():
    preds = _synthetic_predictions()
    with pytest.raises(ValueError, match="missing columns"):
        group_bootstrap_deltas(preds.drop(columns="group_id"))
    with pytest.raises(ValueError, match="no predictions"):
        group_bootstrap_deltas(preds[~((preds["seed"] == 0) & (preds["target"] == "T") & (preds["arm"] == "leak"))])


# --------------------------------------------------------------------------
# accuracy metric (multi-class models)
# --------------------------------------------------------------------------


def _accuracy_predictions(n_seeds=3, n_working=20, n_ref=15, leak_acc=0.99, clean_acc=0.7, ref_acc=0.7, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_seeds):
        for arm in ("leak", "clean"):
            for target, prefix, n in (("R", "w", n_working), ("T", "r", n_ref)):
                p = (leak_acc if arm == "leak" else clean_acc) if target == "R" else ref_acc
                for i in range(n):
                    for _ in range(4):
                        rows.append((s, arm, target, f"{prefix}{i}", bool(rng.random() < p)))
    return pd.DataFrame(rows, columns=["seed", "arm", "target", "group_id", "correct"])


def test_accuracy_metric_point_estimate_is_paired_difference_of_accuracies():
    preds = _accuracy_predictions()
    res = group_bootstrap_deltas(preds, n_resamples=300, metric="accuracy")
    acc = preds.groupby(["seed", "arm", "target"])["correct"].mean().unstack(["arm", "target"])
    expected = ((acc[("leak", "R")] - acc[("leak", "T")]) - (acc[("clean", "R")] - acc[("clean", "T")])).mean()
    assert res.intervals["inf"].point_estimate == pytest.approx(expected)
    assert res.intervals["inf"].lower > 0.15  # ~0.29 true inflation, clearly nonzero
    np.testing.assert_allclose(res.replicates["inf"] - res.replicates["deg"], res.replicates["tot"])


def test_accuracy_metric_needs_correct_column_and_valid_metric():
    preds = _accuracy_predictions()
    with pytest.raises(ValueError, match="missing columns"):
        group_bootstrap_deltas(preds.drop(columns="correct"), metric="accuracy")
    with pytest.raises(ValueError, match="metric must be"):
        group_bootstrap_deltas(preds, metric="f1")
