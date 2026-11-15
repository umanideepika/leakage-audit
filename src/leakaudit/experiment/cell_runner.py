"""Runs one full quantification cell (methodology §6): for each seed,
constructs clean/leaky arms (M3), fits and scores each (M5, via
`arm_scoring`), and feeds the paired per-seed R/T arrays into M4b's
estimator and bootstrap machinery via `build_report`.

Only L3 is runnable here. Methodology §6.5 is explicit that Kaggle "hosts no
reference set and contributes no Δ" (§6.1: "Only OASIS-1 can host a
reference set"), so L2 — despite having a working detector (M2) and
injection mechanism (M3) — can never produce Δ_inf/Δ_deg/Δ_tot under this
methodology. `run_quantification_cell` refuses L2 with that reasoning
rather than silently attempting it and failing partway through.

A single seed's trial can fail to produce a usable R (a small, imbalanced
labeled cohort can produce a single-class test fold for some severity/seed
combinations, which AUROC leaves undefined — see `oasis_l3_data.py`'s own
sample-size caveat). Failed trials are skipped and reported, never silently
dropped from the trial count or silently imputed; a cell with too few
surviving seeds reports no `QuantificationReport` at all rather than one
built from a thin, cherry-picked subset.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from leakaudit.evaluation.reporting import QuantificationReport, build_report
from leakaudit.evaluation.group_bootstrap import group_bootstrap_deltas
from leakaudit.experiment.arm_scoring import score_arm, score_arm_with_predictions
from leakaudit.injection.arms import construct_arms

_QUANTIFIABLE_TYPES = ("L3",)  # the only type with a dataset able to host D_ref (methodology §6.1)
_MIN_SUCCESSFUL_SEEDS = 2  # a bootstrap interval needs at least 2 points to be meaningful


@dataclass(frozen=True)
class CellRunResult:
    report: QuantificationReport  # None if too few seeds succeeded
    dataset_name: str
    leakage_type: str
    severity: float
    n_seeds_requested: int
    n_seeds_succeeded: int
    failed_seeds: tuple  # (seed, reason) pairs
    # Subject-level intervals (evaluation.group_bootstrap); None unless the
    # cell was run with `group_col`. `group_bootstrap_error` explains a None
    # when a bootstrap was requested but could not be computed.
    group_bootstrap: object = None
    group_bootstrap_error: str | None = None
    predictions: pd.DataFrame | None = None


def run_quantification_cell(
    dataset_name: str,
    leakage_type: str,
    registry_working_set: pd.DataFrame,
    feature_table: pd.DataFrame,
    d_ref_feature_table: pd.DataFrame,
    transform_factory: Callable,
    model_factory_by_seed: Callable,
    record_id_col: str,
    label_col: str,
    metric: str,
    severity: float,
    seeds: list,
    test_fraction: float,
    config_path: str,
    git_commit: str,
    bootstrap_seed: int,
    positive_label=None,
    sesoi=None,
    group_col: str | None = None,
    group_bootstrap_resamples: int = 2000,
) -> CellRunResult:
    """With `group_col` set (AUROC only), per-record predictions are kept
    and a subject-level BCa interval is added alongside the seed-level one;
    seed-level results are unchanged either way. `group_bootstrap_resamples`
    <= 0 keeps the predictions but skips the bootstrap (for callers that
    time the cell and want to bootstrap outside the timed region)."""
    if group_col is not None and metric != "auroc":
        raise ValueError("group-level bootstrap is implemented for metric='auroc' only")
    if leakage_type not in _QUANTIFIABLE_TYPES:
        raise ValueError(
            f"{leakage_type} cannot be quantified under this methodology -- only "
            f"{_QUANTIFIABLE_TYPES} has a dataset able to host a reference set "
            f"(methodology §6.1, §6.5). {leakage_type} may have a working detector "
            f"and injection mechanism (M2, M3) without ever being quantifiable."
        )

    r_leak, r_clean, t_leak, t_clean = [], [], [], []
    succeeded_seeds, failed_seeds = [], []
    prediction_frames: list[pd.DataFrame] = []

    for seed in seeds:
        try:
            arms = construct_arms(registry_working_set, leakage_type, severity, seed, test_fraction)
            # s=seed binds the loop variable's *current value*, not a
            # reference to the loop variable itself -- without it every
            # closure below would share whichever seed the loop ends on.
            model_factory = lambda s=seed: model_factory_by_seed(s)
            if group_col is None:
                leak_r, leak_t = score_arm(
                    arms.leaky_arm.fold, feature_table, d_ref_feature_table,
                    transform_factory, model_factory, record_id_col, label_col, metric, positive_label,
                )
                clean_r, clean_t = score_arm(
                    arms.clean_arm.fold, feature_table, d_ref_feature_table,
                    transform_factory, model_factory, record_id_col, label_col, metric, positive_label,
                )
            else:
                seed_preds = []
                for arm_name, arm in (("leak", arms.leaky_arm), ("clean", arms.clean_arm)):
                    r, t, preds = score_arm_with_predictions(
                        arm.fold, feature_table, d_ref_feature_table, transform_factory, model_factory,
                        record_id_col, label_col, group_col, positive_label,
                    )
                    seed_preds.append(preds.assign(seed=seed, arm=arm_name))
                    if arm_name == "leak":
                        leak_r, leak_t = r, t
                    else:
                        clean_r, clean_t = r, t
                prediction_frames.extend(seed_preds)
        except ValueError as exc:
            failed_seeds.append((seed, str(exc)))
            continue

        r_leak.append(leak_r)
        r_clean.append(clean_r)
        t_leak.append(leak_t)
        t_clean.append(clean_t)
        succeeded_seeds.append(seed)

    report = None
    if len(succeeded_seeds) >= _MIN_SUCCESSFUL_SEEDS:
        report = build_report(
            dataset_name=dataset_name,
            leakage_type=leakage_type,
            severity=severity,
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

    group_result, group_error, predictions = None, None, None
    if group_col is not None and prediction_frames:
        predictions = pd.concat(prediction_frames, ignore_index=True)
        if len(succeeded_seeds) >= _MIN_SUCCESSFUL_SEEDS and group_bootstrap_resamples > 0:
            try:
                group_result = group_bootstrap_deltas(
                    predictions, confidence_level=0.95, seed=bootstrap_seed, n_resamples=group_bootstrap_resamples
                )
            except ValueError as exc:
                group_error = str(exc)

    return CellRunResult(
        report=report,
        dataset_name=dataset_name,
        leakage_type=leakage_type,
        severity=severity,
        n_seeds_requested=len(seeds),
        n_seeds_succeeded=len(succeeded_seeds),
        failed_seeds=tuple(failed_seeds),
        group_bootstrap=group_result,
        group_bootstrap_error=group_error,
        predictions=predictions,
    )
