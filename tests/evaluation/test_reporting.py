import numpy as np
import pytest

from leakaudit.evaluation.reporting import build_report


def _synthetic_scores(seed=0, n=20):
    rng = np.random.default_rng(seed)
    r_leak = rng.normal(0.90, 0.02, size=n)
    r_clean = rng.normal(0.80, 0.02, size=n)
    t_leak = rng.normal(0.70, 0.02, size=n)
    t_clean = rng.normal(0.72, 0.02, size=n)
    return r_leak, r_clean, t_leak, t_clean


def test_build_report_assembles_deltas_and_provenance():
    r_leak, r_clean, t_leak, t_clean = _synthetic_scores()
    seed_list = list(range(20))

    report = build_report(
        dataset_name="synthetic",
        leakage_type="L3",
        severity=0.5,
        r_leak=r_leak,
        r_clean=r_clean,
        t_leak=t_leak,
        t_clean=t_clean,
        seed_list=seed_list,
        config_path="configs/synthetic.yaml",
        git_commit="deadbeef",
        bootstrap_seed=0,
    )

    assert report.dataset_name == "synthetic"
    assert report.n_seeds == 20
    assert report.delta_inf.lower <= report.delta_inf.point_estimate <= report.delta_inf.upper
    assert report.seed_list == tuple(seed_list)
    assert report.standardized_inflation is None
    assert report.equivalence_deg is None


def test_build_report_computes_standardized_inflation_when_requested():
    r_leak, r_clean, t_leak, t_clean = _synthetic_scores()
    report = build_report(
        dataset_name="synthetic",
        leakage_type="L3",
        severity=0.5,
        r_leak=r_leak,
        r_clean=r_clean,
        t_leak=t_leak,
        t_clean=t_clean,
        seed_list=list(range(20)),
        config_path="c.yaml",
        git_commit="abc",
        bootstrap_seed=0,
        standardize=True,
    )
    assert report.standardized_inflation is not None


def test_build_report_computes_equivalence_when_sesoi_given():
    r_leak, r_clean, t_leak, t_clean = _synthetic_scores()
    report = build_report(
        dataset_name="synthetic",
        leakage_type="L3",
        severity=0.5,
        r_leak=r_leak,
        r_clean=r_clean,
        t_leak=t_leak,
        t_clean=t_clean,
        seed_list=list(range(20)),
        config_path="c.yaml",
        git_commit="abc",
        bootstrap_seed=0,
        sesoi=0.01,
    )
    assert report.equivalence_inf is not None
    assert report.equivalence_deg is not None
    assert report.equivalence_tot is not None
    assert report.equivalence_deg.outcome in {"equivalent_to_zero", "detectably_nonzero", "undecided"}


def test_raises_when_seed_list_length_mismatches_score_arrays():
    r_leak, r_clean, t_leak, t_clean = _synthetic_scores(n=20)
    with pytest.raises(ValueError, match="seed_list length"):
        build_report(
            dataset_name="synthetic",
            leakage_type="L3",
            severity=0.5,
            r_leak=r_leak,
            r_clean=r_clean,
            t_leak=t_leak,
            t_clean=t_clean,
            seed_list=list(range(19)),  # mismatched
            config_path="c.yaml",
            git_commit="abc",
            bootstrap_seed=0,
        )


def test_to_frame_produces_one_row_with_provenance_and_deltas():
    r_leak, r_clean, t_leak, t_clean = _synthetic_scores()
    report = build_report(
        dataset_name="synthetic",
        leakage_type="L3",
        severity=0.5,
        r_leak=r_leak,
        r_clean=r_clean,
        t_leak=t_leak,
        t_clean=t_clean,
        seed_list=list(range(20)),
        config_path="configs/synthetic.yaml",
        git_commit="deadbeef",
        bootstrap_seed=0,
    )

    frame = report.to_frame()

    assert len(frame) == 1
    assert frame.iloc[0]["config_path"] == "configs/synthetic.yaml"
    assert frame.iloc[0]["git_commit"] == "deadbeef"
    assert "delta_inf_point" in frame.columns
    assert "standardized_inflation_point" not in frame.columns  # not requested
    assert "equivalence_deg_outcome" not in frame.columns  # no sesoi given


def test_to_frame_includes_standardized_inflation_and_equivalence_columns_when_present():
    r_leak, r_clean, t_leak, t_clean = _synthetic_scores()
    report = build_report(
        dataset_name="synthetic",
        leakage_type="L3",
        severity=0.5,
        r_leak=r_leak,
        r_clean=r_clean,
        t_leak=t_leak,
        t_clean=t_clean,
        seed_list=list(range(20)),
        config_path="c.yaml",
        git_commit="abc",
        bootstrap_seed=0,
        sesoi=0.01,
        standardize=True,
    )

    frame = report.to_frame()

    assert "standardized_inflation_point" in frame.columns
    assert "equivalence_inf_outcome" in frame.columns
    assert "equivalence_deg_outcome" in frame.columns
    assert "equivalence_tot_outcome" in frame.columns
