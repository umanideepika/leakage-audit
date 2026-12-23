# 004: Multi-model comparison (L3 group leakage)

Cohort: full OASIS-1 release (188 working-set, 47 reference-set labelled subjects).

## Purpose

`002-subject-wise-split/` quantifies L3 leakage with one model family
(logistic regression). The methodology (`docs/methodology.md`) treats model
family as a blocking factor, not a fixed choice. This experiment repeats 002 with three families
to check whether Δ_inf/Δ_deg/Δ_tot, and the conclusions drawn from them,
depend on the model.

The existing modules are reused as built: `oasis_l3_data`, `construct_arms`,
`run_quantification_cell`/`score_arm`, `StandardScaler`,
`render_markdown_table`, and `run_detector_validation`. The only additions
are two model classes (`LinearSVMModel`, `RandomForestModel` in
`models/classifier.py`), registered through the existing `model_factory`
extension point, and the orchestration script
(`experiment/run_multi_model_comparison.py`). Neither `run_experiment.py`,
`cell_runner.py`, nor anything upstream is modified.

## Models evaluated

| Model | Implementation | Why this one |
|---|---|---|
| Logistic regression | `sklearn.linear_model.LogisticRegression` (existing) | Baseline family, unchanged |
| Linear SVM | `sklearn.svm.LinearSVC` inside `CalibratedClassifierCV` (sigmoid, cv=3) | Linear, but a different loss. Calibration is needed because the AUROC path in `models.pipeline.score_pipeline` calls `predict_proba`, which plain `LinearSVC` lacks; that path was reused unmodified rather than changed to accept `decision_function` scores |
| Random forest | `sklearn.ensemble.RandomForestClassifier` (200 trees) | Nonlinear, high-capacity, native `predict_proba` |

**XGBoost/LightGBM were not added.** Neither is installed or listed in
`pyproject.toml`, and `pip` was not available in the environment used. They
were optional ("if already supported"), and this experiment extends the
framework rather than redesigning it, so a new heavy dependency was not
justified.

## Protocol

Identical to `002-subject-wise-split/` except for the model: same dataset
(OASIS-1 labelled subjects), same working set/`D_ref` split (188 / 47
subjects, the committed `D_ref` partition), same features
(`Age`/`eTIV`/`nWBV`/`ASF`), same severities ρ ∈ {0.0, 0.25, 0.5, 0.75, 1.0},
same 20 seeds, same `test_fraction` (0.2), same metric (AUROC), same SESOI
(0.01), same estimator and BCa bootstrap. **Detector verdicts are computed
once, not per model**: `audit_structural_split` never fits a model, so a
per-model run would repeat the same result three times. Config:
`configs/experiment/004-multi-model-comparison.yaml`.

## Status

complete

## Conclusion

See `RESULTS.md`.
