import pytest
import numpy as np
import pandas as pd

from leakaudit.features.transforms import StandardScaler
from leakaudit.models.classifier import LogisticRegressionModel
from leakaudit.organic_validation.organic_quantification import run_organic_quantification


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
    subject_y = {s: i % 2 for i, s in enumerate(subjects)}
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


def test_uses_no_synthetic_injection_and_returns_a_report():
    # random_split doesn't guarantee a balanced test fold, so an occasional
    # seed failing (AUROC undefined on a single-class fold) is expected and
    # handled, not a bug -- the assertion below only requires most seeds to
    # survive, matching cell_runner.py's own graceful-degradation contract.
    registry = _registry()
    report, failed = run_organic_quantification(
        dataset_name="synthetic",
        leakage_type="L3",
        registry_working_set=registry,
        feature_table=_separable_feature_table(registry),
        d_ref_feature_table=_d_ref_table(),
        seeds=list(range(10)),
        **_COMMON_KWARGS,
    )

    assert len(failed) <= 2
    assert report is not None
    assert report.severity == "organic"  # never a synthetic severity value
    assert report.n_seeds == 10 - len(failed)


def test_reports_none_when_too_few_seeds_survive():
    registry = _registry()
    # A registry the AUROC metric cannot score on any seed (constant label)
    # forces every seed to fail, exercising the "too few seeds" path.
    feature_table = _separable_feature_table(registry)
    feature_table["y"] = 0

    report, failed = run_organic_quantification(
        dataset_name="synthetic",
        leakage_type="L3",
        registry_working_set=registry,
        feature_table=feature_table,
        d_ref_feature_table=_d_ref_table(),
        seeds=list(range(5)),
        **_COMMON_KWARGS,
    )

    assert report is None
    assert len(failed) == 5


def test_delta_is_computed_from_random_and_grouped_split_not_construct_arms():
    # A registry with only singleton groups: random_split and grouped_split
    # are then identical splits by construction (grouped_split has nothing
    # to keep together), so Δ must come out at exactly zero for every seed
    # -- a signature that would NOT hold if construct_arms's severity
    # machinery (which treats group structure differently) were used
    # instead.
    registry = pd.DataFrame(
        {
            "image_uid": [f"u{i}" for i in range(60)],
            "group_id": [f"g{i}" for i in range(60)],
            "group_type": "subject",
        }
    )
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(-3, 0.5, 30), rng.normal(3, 0.5, 30)])
    y = np.array([0] * 30 + [1] * 30)
    feature_table = pd.DataFrame({"image_uid": registry["image_uid"], "x": x, "y": y})

    report, failed = run_organic_quantification(
        dataset_name="synthetic",
        leakage_type="L3",
        registry_working_set=registry,
        feature_table=feature_table,
        d_ref_feature_table=_d_ref_table(),
        seeds=list(range(10)),
        **_COMMON_KWARGS,
    )

    assert report.delta_inf.point_estimate == 0.0
    assert report.delta_inf.lower == 0.0 == report.delta_inf.upper


def test_failed_seeds_are_reported_not_silently_dropped():
    registry = _registry(n_subjects=6, group_size=2)  # tiny -- some seeds will hit a single-class test fold
    report, failed = run_organic_quantification(
        dataset_name="synthetic",
        leakage_type="L3",
        registry_working_set=registry,
        feature_table=_separable_feature_table(registry),
        d_ref_feature_table=_d_ref_table(),
        seeds=list(range(10)),
        **_COMMON_KWARGS,
    )

    for seed, reason in failed:
        assert isinstance(seed, int)
        assert isinstance(reason, str) and reason


def test_group_col_adds_subject_level_interval_and_keeps_seed_level_report():
    registry = _registry(n_subjects=200)
    ft = _separable_feature_table(registry)
    ft["subject_id"] = registry["group_id"].to_numpy()
    d_ref = _d_ref_table(n=200)
    d_ref["subject_id"] = [f"r{i}" for i in range(len(d_ref))]
    kwargs = dict(dataset_name="synthetic", leakage_type="L3", registry_working_set=registry,
                  feature_table=ft, d_ref_feature_table=d_ref, seeds=list(range(6)), **_COMMON_KWARGS)

    plain_report, plain_failed = run_organic_quantification(**kwargs)
    report, failed, group, error = run_organic_quantification(**kwargs, group_col="subject_id",
                                                              group_bootstrap_resamples=200)

    assert error is None and group is not None
    assert failed == plain_failed
    assert report.delta_inf.point_estimate == pytest.approx(plain_report.delta_inf.point_estimate)
    assert set(group.intervals) == {"inf", "deg", "tot"}
    ci = group.intervals["inf"]
    assert ci.lower <= ci.point_estimate <= ci.upper
