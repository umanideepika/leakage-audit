"""Subject-level (group) bootstrap intervals for the leakage deltas.

`evaluation.bootstrap.bca_confidence_interval` resamples *seeds*. Seeds are
computational replicates of one fixed cohort, so that interval measures
algorithmic variance only. It says nothing about how the estimate would move
if a different set of subjects had been sampled, which is the uncertainty a
reader of a 39- or 400-subject study actually cares about.

This module resamples *groups* (subjects, or content clusters) instead:

  outer level: draw groups with replacement -> integer weight per group
  inner level: for every seed, recompute R_leak, R_clean, T_leak, T_clean
               as weighted AUROCs over that seed's predictions, form the
               per-seed deltas, and average over seeds

The same group weights are applied to every seed and both arms in one
replicate, so the paired (within-seed, clean-vs-leak) structure of the
estimator is preserved. Seeds stay fixed: they are averaged, never resampled.

Intervals are BCa, with the acceleration constant from a leave-one-group-out
jackknife. `scipy.stats.bootstrap` cannot be used directly because a
replicate can be undefined (a resample with only one class in some test
set). Such replicates are dropped and counted, never silently imputed.
`tests/evaluation/test_group_bootstrap.py` checks this implementation
against scipy's BCa on a case where both apply.

Input is a long prediction table, one row per (seed, arm, target, record):

    seed     any hashable seed id
    arm      "leak" | "clean"
    target   "R" (the arm's own held-out fold) | "T" (D_ref)
    group_id the unit of resampling (subject id)
    y_true   binary label
    y_score  positive-class score
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from leakaudit.evaluation.bootstrap import ConfidenceInterval

PREDICTION_COLUMNS = ("seed", "arm", "target", "group_id", "y_true", "y_score")
# Per-record columns each metric needs. "accuracy" takes a boolean `correct`
# column, which also covers multi-class models (weighted accuracy is the
# weighted mean of per-record correctness).
_METRIC_COLUMNS = {"auroc": ("y_true", "y_score"), "accuracy": ("correct",)}
DELTA_NAMES = ("inf", "deg", "tot")
_CELLS = (("leak", "R"), ("clean", "R"), ("leak", "T"), ("clean", "T"))


def weighted_auroc(y_true: np.ndarray, y_score: np.ndarray, weights: np.ndarray) -> float:
    """AUROC where record i counts `weights[i]` times (ties count one half).
    NaN if either class has zero total weight. Equivalent to
    `sklearn.metrics.roc_auc_score(..., sample_weight=weights)`, without its
    per-call overhead (this runs ~10^5-10^6 times per interval)."""
    y_true = np.asarray(y_true).astype(bool)
    y_score = np.asarray(y_score, dtype=float)
    weights = np.asarray(weights, dtype=float)
    w_pos_total = weights[y_true].sum()
    w_neg_total = weights[~y_true].sum()
    if w_pos_total == 0 or w_neg_total == 0:
        return float("nan")

    order = np.argsort(y_score, kind="mergesort")
    s, pos, w = y_score[order], y_true[order], weights[order]
    # Group tied scores: within a tie block, a positive beats every negative
    # strictly below it and ties with negatives in its own block (half credit).
    _, block_start, block_inverse = np.unique(s, return_index=True, return_inverse=True)
    neg_w_per_block = np.bincount(block_inverse, weights=w * ~pos)
    neg_below_block = np.concatenate(([0.0], np.cumsum(neg_w_per_block)[:-1]))
    credit = neg_below_block[block_inverse] + 0.5 * neg_w_per_block[block_inverse]
    return float((w * pos * credit).sum() / (w_pos_total * w_neg_total))


@dataclass(frozen=True)
class GroupBootstrapResult:
    intervals: dict  # delta name -> ConfidenceInterval
    n_groups: int
    n_seeds: int
    n_resamples_requested: int
    n_resamples_used: int  # replicates where every AUROC was defined
    replicates: dict  # delta name -> np.ndarray of replicate values (kept for plots / audits)


class _PreparedPredictions:
    """Index arrays per (seed, cell), built once so each replicate is only
    a weight lookup plus four weighted AUROCs per seed."""

    def __init__(self, predictions: pd.DataFrame, metric: str = "auroc"):
        if metric not in _METRIC_COLUMNS:
            raise ValueError(f"metric must be one of {sorted(_METRIC_COLUMNS)}, got {metric!r}")
        self.metric = metric
        required = ("seed", "arm", "target", "group_id") + _METRIC_COLUMNS[metric]
        missing = set(required) - set(predictions.columns)
        if missing:
            raise ValueError(f"predictions table is missing columns {sorted(missing)}")
        if predictions.empty:
            raise ValueError("predictions table is empty")
        bad_arm = set(predictions["arm"]) - {"leak", "clean"}
        bad_target = set(predictions["target"]) - {"R", "T"}
        if bad_arm or bad_target:
            raise ValueError(f"unexpected arm/target values: {sorted(bad_arm | bad_target)}")

        self.group_labels, group_codes = np.unique(predictions["group_id"].astype(str), return_inverse=True)
        self.n_groups = len(self.group_labels)
        self.seeds = sorted(predictions["seed"].unique(), key=str)

        self.cells = {}
        keyed = predictions.assign(_g=group_codes)
        for seed in self.seeds:
            per_seed = keyed[keyed["seed"] == seed]
            for arm, target in _CELLS:
                part = per_seed[(per_seed["arm"] == arm) & (per_seed["target"] == target)]
                if part.empty:
                    raise ValueError(f"seed {seed!r} has no predictions for arm={arm!r}, target={target!r}")
                if metric == "auroc":
                    values = (part["y_true"].to_numpy().astype(bool), part["y_score"].to_numpy(dtype=float))
                else:
                    values = (part["correct"].to_numpy().astype(float),)
                self.cells[(seed, arm, target)] = (*values, part["_g"].to_numpy())

    def _score(self, cell: tuple, group_weights: np.ndarray) -> float:
        if self.metric == "auroc":
            y, s, g = cell
            return weighted_auroc(y, s, group_weights[g])
        correct, g = cell
        w = group_weights[g]
        total = w.sum()
        return float((w * correct).sum() / total) if total > 0 else float("nan")

    def mean_deltas(self, group_weights: np.ndarray) -> np.ndarray:
        """[mean Δ_inf, mean Δ_deg, mean Δ_tot] over seeds; NaN if any
        weighted score is undefined under these weights."""
        per_seed = np.empty((len(self.seeds), 3))
        for i, seed in enumerate(self.seeds):
            scores = {}
            for arm, target in _CELLS:
                scores[(arm, target)] = self._score(self.cells[(seed, arm, target)], group_weights)
            r_leak, r_clean = scores[("leak", "R")], scores[("clean", "R")]
            t_leak, t_clean = scores[("leak", "T")], scores[("clean", "T")]
            d_inf = (r_leak - t_leak) - (r_clean - t_clean)
            d_deg = t_clean - t_leak
            per_seed[i] = (d_inf, d_deg, d_inf - d_deg)
        return per_seed.mean(axis=0)


def _bca_interval(theta_hat: float, replicates: np.ndarray, jackknife: np.ndarray, confidence_level: float) -> tuple:
    if np.ptp(replicates) == 0.0:
        return theta_hat, theta_hat
    prop_below = (np.sum(replicates < theta_hat) + 0.5 * np.sum(replicates == theta_hat)) / replicates.size
    prop_below = np.clip(prop_below, 1.0 / (replicates.size + 1), 1 - 1.0 / (replicates.size + 1))
    z0 = norm.ppf(prop_below)

    jk = jackknife[np.isfinite(jackknife)]
    diffs = jk.mean() - jk
    denom = 6.0 * (np.sum(diffs**2) ** 1.5)
    accel = float(np.sum(diffs**3) / denom) if denom > 0 else 0.0

    alpha = (1 - confidence_level) / 2
    quantiles = []
    for z_alpha in (norm.ppf(alpha), norm.ppf(1 - alpha)):
        adjusted = norm.cdf(z0 + (z0 + z_alpha) / (1 - accel * (z0 + z_alpha)))
        quantiles.append(float(np.quantile(replicates, adjusted)))
    return quantiles[0], quantiles[1]


def group_bootstrap_deltas(
    predictions: pd.DataFrame,
    confidence_level: float = 0.95,
    seed: int = 0,
    n_resamples: int = 9999,
    min_valid_fraction: float = 0.9,
    metric: str = "auroc",
) -> GroupBootstrapResult:
    """BCa intervals for mean Δ_inf, Δ_deg, Δ_tot, resampling groups.

    `metric`: "auroc" (binary; needs y_true, y_score) or "accuracy" (any
    number of classes; needs a boolean `correct` column).

    Raises if fewer than `min_valid_fraction` of replicates are defined:
    dropping a large share of resamples would bias the interval toward
    resamples that happen to keep both classes, and that bias should be
    surfaced, not absorbed.
    """
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}")
    prepared = _PreparedPredictions(predictions, metric)
    n_groups = prepared.n_groups

    theta_hat = prepared.mean_deltas(np.ones(n_groups))
    if not np.all(np.isfinite(theta_hat)):
        raise ValueError("deltas are undefined on the observed data (a test set contains a single class)")

    rng = np.random.default_rng(seed)
    replicates = np.empty((n_resamples, 3))
    for b in range(n_resamples):
        weights = np.bincount(rng.integers(0, n_groups, size=n_groups), minlength=n_groups).astype(float)
        replicates[b] = prepared.mean_deltas(weights)
    valid = np.all(np.isfinite(replicates), axis=1)
    n_valid = int(valid.sum())
    if n_valid < min_valid_fraction * n_resamples:
        raise ValueError(
            f"only {n_valid}/{n_resamples} bootstrap replicates had every AUROC defined; "
            "the cohort is too small or too imbalanced for a group bootstrap at this resolution"
        )
    replicates = replicates[valid]

    jackknife = np.empty((n_groups, 3))
    for j in range(n_groups):
        weights = np.ones(n_groups)
        weights[j] = 0.0
        jackknife[j] = prepared.mean_deltas(weights)

    intervals = {}
    for k, name in enumerate(DELTA_NAMES):
        lower, upper = _bca_interval(theta_hat[k], replicates[:, k], jackknife[:, k], confidence_level)
        intervals[name] = ConfidenceInterval(float(theta_hat[k]), lower, upper, confidence_level)

    return GroupBootstrapResult(
        intervals=intervals,
        n_groups=n_groups,
        n_seeds=len(prepared.seeds),
        n_resamples_requested=n_resamples,
        n_resamples_used=n_valid,
        replicates={name: replicates[:, k] for k, name in enumerate(DELTA_NAMES)},
    )
