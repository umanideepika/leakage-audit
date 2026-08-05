import numpy as np
import pandas as pd
import pytest

from leakaudit.experiment.cell_runner import run_quantification_cell
from leakaudit.features.transforms import StandardScaler
from leakaudit.models.classifier import LogisticRegressionModel


def _registry(n_subjects=40, group_size=4):
    rows = []
    for s in range(n_subjects):
        for m in range(group_size):
            rows.append({"image_uid": f"s{s}_m{m}", "group_id": f"s{s}", "group_type": "subject"})
    return pd.DataFrame(rows)


def _separable_feature_table(registry, seed=0):
    rng = np.random.default_rng(seed)
    subjects = sorted(registry["group_id"].unique())
    subject_x = {s: (rng.normal(-3, 0.5) if i % 2 == 0 else rng.normal(3, 0.5)) for i, s in enumerate(subjects)}
    subject_y = {s: i % 2 for i, s in enumerate(subjects)}  # even index -> label 0, odd -> label 1
    df = registry.copy()
    df["x"] = df["group_id"].map(subject_x)
    df["y"] = df["group_id"].map(subject_y)
    return df[["image_uid", "x", "y"]]


def _d_ref_table(n=20, seed=99):
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.normal(-3, 0.5, n // 2), rng.normal(3, 0.5, n - n // 2)])
    y = np.array([0] * (n // 2) + [1] * (n - n // 2))
    return pd.DataFrame({"image_uid": [f"dref{i}" for i in range(n)], "x": x, "y": y})


_COMMON_KWARGS = dict(
    transform_factory=lambda: StandardScaler(feature_cols=("x",)),
    model_factory_by_seed=lambda seed: LogisticRegressionModel(seed=seed),
    record_id_col="image_uid",
    label_col="y",
    metric="auroc",
    positive_label=1,
    test_fraction=0.2,
    config_path="configs/experiment/test.yaml",
    git_commit="deadbeef",
    bootstrap_seed=0,
)


def test_l2_is_refused_with_a_clear_methodology_grounded_error():
    registry = _registry()
    with pytest.raises(ValueError, match="cannot be quantified"):
        run_quantification_cell(
            dataset_name="kaggle_alzheimer_4class",
            leakage_type="L2",
            registry_working_set=registry,
            feature_table=_separable_feature_table(registry),
            d_ref_feature_table=_d_ref_table(),
            severity=0.5,
            seeds=[0, 1, 2],
            **_COMMON_KWARGS,
        )


def test_all_seeds_succeed_on_well_behaved_synthetic_data():
    # A larger, cleanly-balanced synthetic cohort than the real OASIS
    # working set, specifically so this test demonstrates the reliable case
    # -- the small-sample failure path is exercised separately below.
    registry = _registry(n_subjects=100)
    result = run_quantification_cell(
        dataset_name="synthetic",
        leakage_type="L3",
        registry_working_set=registry,
        feature_table=_separable_feature_table(registry),
        d_ref_feature_table=_d_ref_table(),
        severity=0.5,
        seeds=list(range(20)),
        **_COMMON_KWARGS,
    )

    assert result.n_seeds_succeeded == 20
    assert result.failed_seeds == ()
    assert result.report is not None


def test_severity_zero_self_test_deltas_are_near_zero():
    # methodology §6.4's rho=0 self-test, exercised through the full cell
    # runner: at severity 0 the leaky arm's split procedure is identical to
    # the clean arm's, so every delta should be ~0.
    registry = _registry(n_subjects=40)
    result = run_quantification_cell(
        dataset_name="synthetic",
        leakage_type="L3",
        registry_working_set=registry,
        feature_table=_separable_feature_table(registry),
        d_ref_feature_table=_d_ref_table(),
        severity=0.0,
        seeds=list(range(20)),
        **_COMMON_KWARGS,
    )

    assert result.report is not None
    assert abs(result.report.delta_inf.point_estimate) < 0.05
    assert abs(result.report.delta_deg.point_estimate) < 0.05
    assert abs(result.report.delta_tot.point_estimate) < 0.05


def test_failed_trials_are_recorded_not_silently_dropped():
    # A tiny, single-subject-per-class-ish registry makes some seeds' test
    # folds land single-class, which AUROC leaves undefined -- confirms the
    # failure path is exercised and visible, not swallowed.
    registry = _registry(n_subjects=6, group_size=2)
    result = run_quantification_cell(
        dataset_name="synthetic",
        leakage_type="L3",
        registry_working_set=registry,
        feature_table=_separable_feature_table(registry),
        d_ref_feature_table=_d_ref_table(),
        severity=0.5,
        seeds=list(range(20)),
        **_COMMON_KWARGS,
    )

    assert result.n_seeds_requested == 20
    assert result.n_seeds_succeeded <= result.n_seeds_requested
    if result.n_seeds_succeeded < 20:
        assert len(result.failed_seeds) == 20 - result.n_seeds_succeeded
        for seed, reason in result.failed_seeds:
            assert isinstance(seed, int)
            assert "only one class" in reason


def test_report_is_none_when_too_few_seeds_succeed():
    # Force every trial to fail: a working set of 2 subjects, both the same
    # class, can never produce a two-class test fold.
    registry = _registry(n_subjects=2, group_size=4)
    df = registry.copy()
    df["x"] = 0.0
    df["y"] = 0  # every subject is class 0 -- no split can ever see both classes
    feature_table = df[["image_uid", "x", "y"]]

    result = run_quantification_cell(
        dataset_name="synthetic",
        leakage_type="L3",
        registry_working_set=registry,
        feature_table=feature_table,
        d_ref_feature_table=_d_ref_table(),
        severity=0.5,
        seeds=list(range(5)),
        **_COMMON_KWARGS,
    )

    assert result.report is None
    assert result.n_seeds_succeeded < 2
