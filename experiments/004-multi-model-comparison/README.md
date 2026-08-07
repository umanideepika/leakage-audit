# 004 — Multi-model comparison (L3 group leakage)

## Purpose

`002-subject-wise-split/` quantifies L3 leakage using exactly one model
family (logistic regression). Methodology §6.5 treats model family as a
blocking/experimental factor, not a fixed choice — this experiment extends
002 across three families to check whether Δ_inf/Δ_deg/Δ_tot, and any
conclusion drawn from them, depend on which model was fit.

**No framework change.** Every module this experiment calls is reused
exactly as built: `oasis_l3_data` (M6), `construct_arms` (M3),
`run_quantification_cell`/`score_arm` (M6), `StandardScaler` (M5),
`render_markdown_table` (M6), and `run_detector_validation` (M2). The only
additions are two new model classes (`LinearSVMModel`, `RandomForestModel`
in `models/classifier.py`), populating that module's own pre-existing
`model_factory` extension point, and this orchestration script
(`experiment/run_multi_model_comparison.py`), which does not modify
`run_experiment.py`, `cell_runner.py`, or anything upstream.

## Models evaluated

| Model | Implementation | Why this one |
|---|---|---|
| Logistic regression | `sklearn.linear_model.LogisticRegression` (existing, M5) | Baseline family, unchanged |
| Linear SVM | `sklearn.svm.LinearSVC` inside `CalibratedClassifierCV` (sigmoid, cv=3) | A linear-but-different-loss family; calibration is required because `models.pipeline.score_pipeline`'s AUROC path calls `predict_proba`, which plain `LinearSVC` does not have, and that path was reused unmodified rather than changed to accept `decision_function` scores |
| Random forest | `sklearn.ensemble.RandomForestClassifier` (200 trees) | A nonlinear, high-capacity family, native `predict_proba` |

**XGBoost/LightGBM were not added.** Neither is installed in this
environment, neither is a `pyproject.toml` dependency, and there is no
`pip` available in this sandbox to add them — "if already supported" is not
met, so per the milestone's own conditional they are skipped rather than
pulling in a new heavy dependency for a task explicitly scoped to *extend*,
not *redesign*, the framework.

## Protocol

Identical to `002-subject-wise-split/` in every respect except which model
is fit: same dataset (OASIS-1, 25 labeled subjects), same working
set/`D_ref` split (21 / 4 subjects, the already-committed M4a partition),
same features (`Age`/`eTIV`/`nWBV`/`ASF`), same severities
ρ ∈ {0.0, 0.25, 0.5, 0.75, 1.0}, same 20 seeds, same `test_fraction` (0.2),
same metric (AUROC), same SESOI (0.01), same estimator and BCa bootstrap.
**Detector verdicts are computed once, not once per model** —
`audit_structural_split` never fits a model, so a per-model detector run
would just repeat an identical result three times (see "Results," below,
for why that identity is itself informative). Config:
`configs/experiment/004-multi-model-comparison.yaml`.

## Status

complete

## Conclusion

See `RESULTS.md`.
