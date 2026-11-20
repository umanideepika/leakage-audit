"""Generates every publication table from already-verified, committed
outputs. No table here recomputes a statistic; each reads a CSV another
milestone already wrote and reformats it as a booktabs LaTeX table into
that same experiment's `outputs/<id>/tables/` directory, per
`paper/README.md` rule 2. Run via `python -m leakaudit.reporting.tables`.
"""

from __future__ import annotations

import pandas as pd

from leakaudit.reporting.latex_tables import escape_text, write_booktabs_table
from leakaudit.utils.paths import find_repo_root, resolve


def _fmt_pct(x: float) -> str:
    return f"{100 * x:.1f}\\%"


def _fmt_ci(point: float, low: float, high: float) -> str:
    return f"{point:.4f} [{low:.4f}, {high:.4f}]"


# --- Table 1: dataset characteristics -----------------------------------


def table1_dataset_characteristics(root) -> None:
    kaggle_inv = pd.read_csv(resolve("data/processed/kaggle_alzheimer_4class/inventory.csv", root))
    oasis_reg = pd.read_csv(resolve("data/processed/oasis1/identity_registry.csv", root))
    oasis_clin = pd.read_csv(resolve("data/processed/oasis1/clinical_metadata.csv", root))
    d_ref = pd.read_csv(resolve("data/processed/splits/oasis1/d_ref_partition.csv", root))

    n_kaggle = len(kaggle_inv)
    n_exact = int(kaggle_inv["exact_cluster_id"].notna().sum())
    n_near = int(kaggle_inv["near_dup_cluster_id"].notna().sum())
    n_oasis_records = len(oasis_reg)
    n_oasis_subjects = oasis_reg["group_id"].nunique()
    labeled = oasis_clin.loc[oasis_clin["has_imaging"] & oasis_clin["CDR"].notna()]
    n_labeled = labeled["subject_id"].nunique()
    d_ref_counts = d_ref["partition"].value_counts()

    rows = [
        ["Total images/records", f"{n_kaggle:,}", f"{n_oasis_records:,}"],
        ["Classes / labels", "4 (diagnostic class)", "binary (CDR $>0$)"],
        ["Grouping key shipped", "none", "subject ID"],
        ["Grouping key recovered", "OASIS-1 subject (Sec.~\\ref{sec:identity})", "n/a"],
        ["Exact-duplicate images", f"{n_exact:,} ({_fmt_pct(n_exact / n_kaggle)})", "n/a"],
        ["Near-duplicate images", f"{n_near:,} ({_fmt_pct(n_near / n_kaggle)})", "n/a"],
        ["Subjects with imaging", "200 (recovered)", f"{n_oasis_subjects}"],
        ["Labeled + imaged subjects", "n/a", f"{n_labeled}"],
        [
            "$D_\\mathrm{ref}$ partition",
            "held-out subjects (Sec.~\\ref{sec:cnn})",
            f"working={d_ref_counts.get('working_set', 0)}, $D_\\mathrm{{ref}}$={d_ref_counts.get('d_ref', 0)}",
        ],
        ["Leakage types audited", "L2, L3", "L3"],
    ]
    df = pd.DataFrame(rows, columns=["Characteristic", "Kaggle Alzheimer's 4-class", "OASIS-1"])
    out = resolve("outputs/dataset-and-detector-validation/tables", root)
    write_booktabs_table(
        df, out / "table1-dataset-characteristics.tex",
        caption="Dataset characteristics. Kaggle ships no patient identifier; subjects are recovered by "
        "cross-linking to OASIS-1 (Section~\\ref{sec:identity}). Duplicate counts are exact equality of "
        "SHA-256 and of a 256-bit dHash.",
        label="tab:dataset-characteristics", column_format="lrr",
    )
    print("table1 written")


# --- Table 2: detector self-validation -----------------------------------


def table2_detector_validation(root) -> None:
    rows = []
    for dataset_dir, leakage_type, label in [
        ("kaggle_alzheimer_4class", "L2", "Kaggle (L2)"),
        ("oasis1", "L3", "OASIS-1 (L3)"),
    ]:
        controls = pd.read_csv(resolve(f"data/processed/{dataset_dir}/structural_audit_l{leakage_type[-1]}_trials.csv", root))
        leaky = controls.loc[controls["arm"] == "leaky_control", "verdict"]
        clean = controls.loc[controls["arm"] == "clean_control", "verdict"]
        detection = (leaky == "leaky").mean()
        fpr = (clean == "leaky").mean()

        dose = pd.read_csv(resolve(f"data/processed/{dataset_dir}/injection_dose_response_l{leakage_type[-1]}_trials.csv", root))
        leaky_dose = dose.loc[dose["arm"] == "leaky"]
        rate_by_sev = leaky_dose.groupby("severity")["verdict"].apply(lambda s: (s == "leaky").mean())
        rho_star_upper = min([s for s in rate_by_sev.index if rate_by_sev[s] == 1.0])
        rho_star_lower = max([s for s in rate_by_sev.index if s < rho_star_upper], default=0.0)

        rows.append([label, f"{detection:.2f}", f"{fpr:.2f}", f"$({rho_star_lower}, {rho_star_upper}]$"])

    df = pd.DataFrame(rows, columns=["Dataset (type)", "Detection rate", "FPR", "$\\rho^*$ bound"])
    out = resolve("outputs/dataset-and-detector-validation/tables", root)
    write_booktabs_table(
        df, out / "table2-detector-validation.tex",
        caption="Structural detector self-validation on real data: positive/negative control detection "
        "(20 seeds) and the minimum detectable severity $\\rho^*$, bounded by the 5-point sweep committed "
        "for this validation (finer resolution was not run).",
        label="tab:detector-validation", column_format="lrrr",
    )
    print("table2 written")


# --- Table 3: baseline comparison -----------------------------------


def table3_baseline_comparison(root) -> None:
    df = pd.read_csv(resolve("outputs/baseline-comparison/metrics/baseline_comparison.csv", root))
    out_rows = []
    for _, row in df.iterrows():
        out_rows.append(
            [escape_text(row["dataset_name"]), row["leakage_type"], escape_text(row["detector"]),
             f"{row['detection_rate']:.2f}", f"{row['false_positive_rate']:.2f}", int(row["n_undecidable"])]
        )
    out_df = pd.DataFrame(out_rows, columns=["Dataset", "Type", "Detector", "Detection rate", "FPR", "$n$ undecidable"])
    out = resolve("outputs/baseline-comparison/tables", root)
    write_booktabs_table(
        out_df, out / "table3-baseline-comparison.tex",
        caption="LeakAudit's structural detector vs. trivial and heuristic baselines, both datasets, "
        "at the two endpoint controls (severity 0 and 1). The structural detector's perfect rates hold by "
        "construction (Section~\\ref{sec:setup}); the comparison shows what simpler heuristics miss.",
        label="tab:baseline-comparison", column_format="llrrrr",
    )
    print("table3 written")


# --- Table 4: 002 quantification -----------------------------------


def table4_quantification_002(root) -> None:
    df = pd.read_csv(resolve("outputs/002-subject-wise-split/metrics/quantification.csv", root)).sort_values("severity")
    rows = []
    for _, row in df.iterrows():
        rows.append(
            [
                row["severity"],
                _fmt_ci(row["delta_inf_point"], row["delta_inf_ci_low"], row["delta_inf_ci_high"]),
                _fmt_ci(row["delta_deg_point"], row["delta_deg_ci_low"], row["delta_deg_ci_high"]),
                _fmt_ci(row["delta_tot_point"], row["delta_tot_ci_low"], row["delta_tot_ci_high"]),
                row["equivalence_inf_outcome"].replace("_", " "),
            ]
        )
    out_df = pd.DataFrame(rows, columns=["$\\rho$", "$\\Delta_\\mathrm{inf}$ [95\\% CI]", "$\\Delta_\\mathrm{deg}$ [95\\% CI]", "$\\Delta_\\mathrm{tot}$ [95\\% CI]", "Equivalence"])
    out = resolve("outputs/002-subject-wise-split/tables", root)
    write_booktabs_table(
        out_df, out / "table4-quantification.tex",
        caption="002: L3 quantification, OASIS-1, logistic regression, clinical features (Age/eTIV/nWBV/ASF). "
        "20 seeds/severity, BCa 95\\% intervals, SESOI $=0.01$ AUROC.",
        label="tab:002-quantification", column_format="lllll",
    )
    print("table4 written")


# --- Table 5: multi-model comparison -----------------------------------


def table5_multi_model(root) -> None:
    quant = pd.read_csv(resolve("outputs/004-multi-model-comparison/metrics/quantification_by_model.csv", root))
    runtime = pd.read_csv(resolve("outputs/004-multi-model-comparison/metrics/runtime.csv", root))
    labels = {"logistic_regression": "Logistic regression", "linear_svm": "Linear SVM", "random_forest": "Random forest"}

    rows = []
    for model in quant["model"].unique():
        row1 = quant.loc[(quant["model"] == model) & (quant["severity"] == 1.0)].iloc[0]
        rt = runtime.loc[(runtime["model"] == model) & (runtime["severity"] == 1.0)].iloc[0]
        rows.append(
            [
                labels[model],
                _fmt_ci(row1["delta_inf_point"], row1["delta_inf_ci_low"], row1["delta_inf_ci_high"]),
                row1["equivalence_inf_outcome"].replace("_", " "),
                f"{rt['seconds_per_seed_pair']:.4f}",
            ]
        )
    out_df = pd.DataFrame(rows, columns=["Model", "$\\Delta_\\mathrm{inf}$ [95\\% CI] at $\\rho{=}1.0$", "Equivalence", "s/seed"])
    out = resolve("outputs/004-multi-model-comparison/tables", root)
    write_booktabs_table(
        out_df, out / "table5-multi-model-comparison.tex",
        caption="Model-family comparison on OASIS-1 (clinical features), identical dataset, $D_\\mathrm{ref}$, "
        "splits and seeds; seed-level BCa 95\\% intervals at $\\rho{=}1$ (subject-level intervals in "
        "Table~\\ref{tab:subject-level-ci}).",
        label="tab:multi-model", column_format="lllr",
    )
    print("table5 written")


# --- Table 6: Yagis reproduction accuracy comparison -----------------------------------


def table6_yagis_accuracy(root) -> None:
    acc = pd.read_csv(resolve("outputs/003-yagis2021-reproduction/metrics/accuracy_comparison.csv", root))
    clean_mean, leaky_mean = acc["accuracy_subject_level_clean"].mean(), acc["accuracy_slice_level_leaky"].mean()
    inflation = 100.0 * (leaky_mean - clean_mean) / clean_mean

    rows = [
        ["This reproduction (OASIS-1, logistic regression)", f"{clean_mean:.3f}", f"{leaky_mean:.3f}", f"{inflation:+.1f}\\%"],
        ["Yagis et al. 2021, OASIS (reported)", "--", "--", "+30.0\\%"],
        ["Yagis et al. 2021, ADNI (reported)", "--", "--", "+29.0\\%"],
        ["Yagis et al. 2021, PPMI (reported)", "--", "--", "+48.0\\%"],
        ["Yagis et al. 2021, Versilia/local PD (reported)", "--", "--", "+55.0\\%"],
    ]
    out_df = pd.DataFrame(rows, columns=["Source", "Clean acc.", "Leaky acc.", "Inflation"])
    out = resolve("outputs/003-yagis2021-reproduction/tables", root)
    write_booktabs_table(
        out_df, out / "table6-yagis-accuracy-comparison.tex",
        caption="Accuracy inflation under the literal Yagis et al. 2021 split mechanism vs. their four "
        "reported cohorts. Same direction, smaller magnitude, given an 8x smaller cohort and a logistic-"
        "regression/pixel-statistic classifier substituted for their fine-tuned VGG16/ResNet-18.",
        label="tab:yagis-accuracy", column_format="lrrr",
    )
    print("table6 written")


# --- Table 7: organic validation summary -----------------------------------


def table7_organic_validation(root) -> None:
    detectors = pd.read_csv(resolve("outputs/005-organic-leakage-validation/metrics/detector_outputs.csv", root))
    organic = pd.read_csv(resolve("outputs/005-organic-leakage-validation/metrics/organic_quantification.csv", root)).iloc[0]
    injected = pd.read_csv(resolve("outputs/005-organic-leakage-validation/metrics/injected_reference_quantification.csv", root)).iloc[0]

    rows = [
        ["Structural detector, detection rate", f"{detectors.iloc[0]['detection_rate']:.2f}", "organic"],
        ["Structural detector, FPR", f"{detectors.iloc[0]['false_positive_rate']:.2f}", "organic"],
        ["Anomaly-threshold, detection rate", f"{detectors.iloc[1]['detection_rate']:.2f}", "organic; threshold not held-out tuned"],
        [
            "$\\Delta_\\mathrm{inf}$, seed-level interval",
            _fmt_ci(organic["delta_inf_point"], organic["delta_inf_ci_low"], organic["delta_inf_ci_high"]),
            "organic",
        ],
        *([[
            "$\\Delta_\\mathrm{inf}$, subject-level interval",
            _fmt_ci(organic["delta_inf_point"], organic["group_delta_inf_lower"], organic["group_delta_inf_upper"]),
            "organic",
        ]] if "group_delta_inf_lower" in organic.index and pd.notna(organic["group_delta_inf_lower"]) else []),
        [
            "$\\Delta_\\mathrm{inf}$ (reference)",
            _fmt_ci(injected["delta_inf_point"], injected["delta_inf_ci_low"], injected["delta_inf_ci_high"]),
            "injected, severity 1.0 (reference only)",
        ],
    ]
    out_df = pd.DataFrame(rows, columns=["Quantity", "Value", "Evidence status"])
    out = resolve("outputs/005-organic-leakage-validation/tables", root)
    write_booktabs_table(
        out_df, out / "table7-organic-validation-summary.tex",
        caption="Organic validation: the slice-level split mechanism of \\citet{yagis2021effect} on OASIS-1, "
        "with no synthetic injection. The structural detector flags it by construction; the effect of the "
        "organic mechanism on a low-capacity model remains undecided, unlike the maximally injected reference.",
        label="tab:organic-validation", column_format="lll",
    )
    print("table7 written")


if __name__ == "__main__":
    _root = find_repo_root()
    table1_dataset_characteristics(_root)
    table2_detector_validation(_root)
    table3_baseline_comparison(_root)
    table4_quantification_002(_root)
    table5_multi_model(_root)
    table6_yagis_accuracy(_root)
    table7_organic_validation(_root)
