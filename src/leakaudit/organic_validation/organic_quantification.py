"""Computes Δ_inf/Δ_deg/Δ_tot using *only* the literal split mechanism an
organic (real, independently-documented) leakage case describes --
`splits.strategies.random_split`/`grouped_split` (M2, unmodified) -- never
`injection.arms.construct_arms`'s severity-parameterized synthetic
injection (M3). This is what makes the resulting Δ estimate eligible to
stand as organic evidence under methodology §7.4, which requires "a
reproduction of the original pipeline," not an injected approximation of it.

Reuses M6's `experiment.arm_scoring.score_arm` and M4b's
`evaluation.reporting.build_report` completely unmodified: neither function
inspects where its `arm_fold` argument came from, so handing `score_arm` a
`random_split`/`grouped_split` fold instead of a `construct_arms`
`InjectedSplit.fold` required no change to either module -- this file is
new orchestration code, not a framework change.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from leakaudit.evaluation.reporting import QuantificationReport, build_report
from leakaudit.experiment.arm_scoring import score_arm
from leakaudit.splits.strategies import grouped_split, random_split

_MIN_SUCCESSFUL_SEEDS = 2  # a bootstrap interval needs at least 2 points to be meaningful -- matches cell_runner.py


def run_organic_quantification(
    dataset_name: str,
    leakage_type: str,
    registry_working_set: pd.DataFrame,
    feature_table: pd.DataFrame,
    d_ref_feature_table: pd.DataFrame,
    transform_factory,
    model_factory_by_seed,
    record_id_col: str,
    label_col: str,
    metric: str,
    seeds: list,
    test_fraction: float,
    config_path: str,
    git_commit: str,
    bootstrap_seed: int,
    positive_label=None,
    sesoi=None,
) -> tuple:
    """Returns `(report_or_none, failed_seeds)`. `report_or_none` is `None`
    if fewer than `_MIN_SUCCESSFUL_SEEDS` seeds produced a usable score
    (e.g. a single-class test fold, which AUROC leaves undefined) --
    matching `cell_runner.run_quantification_cell`'s own failure-reporting
    convention, reused here in spirit since this function is that runner's
    organic-split counterpart, not a call to it.
    """
    image_uids = registry_working_set[record_id_col].tolist()
    r_leak, r_clean, t_leak, t_clean = [], [], [], []
    succeeded_seeds, failed_seeds = [], []

    for seed in seeds:
        try:
            leaky_fold = random_split(image_uids, seed=seed, test_fraction=test_fraction)
            clean_fold = grouped_split(registry_working_set, seed=seed, test_fraction=test_fraction)
            model_factory = lambda s=seed: model_factory_by_seed(s)  # noqa: E731

            leak_r, leak_t = score_arm(
                leaky_fold, feature_table, d_ref_feature_table,
                transform_factory, model_factory, record_id_col, label_col, metric, positive_label,
            )
            clean_r, clean_t = score_arm(
                clean_fold, feature_table, d_ref_feature_table,
                transform_factory, model_factory, record_id_col, label_col, metric, positive_label,
            )
        except ValueError as exc:
            failed_seeds.append((seed, str(exc)))
            continue

        r_leak.append(leak_r)
        r_clean.append(clean_r)
        t_leak.append(leak_t)
        t_clean.append(clean_t)
        succeeded_seeds.append(seed)

    if len(succeeded_seeds) < _MIN_SUCCESSFUL_SEEDS:
        return None, tuple(failed_seeds)

    report: QuantificationReport = build_report(
        dataset_name=dataset_name,
        leakage_type=leakage_type,
        severity="organic",  # not a synthetic severity -- see module docstring
        r_leak=np.array(r_leak),
        r_clean=np.array(r_clean),
        t_leak=np.array(t_leak),
        t_clean=np.array(t_clean),
        seed_list=succeeded_seeds,
        config_path=config_path,
        git_commit=git_commit,
        bootstrap_seed=bootstrap_seed,
        sesoi=sesoi,
    )
    return report, tuple(failed_seeds)
