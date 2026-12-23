"""Summary tables and figures for the identity, detector and CNN experiments.

    python -m leakaudit.reporting.summary_artifacts

Reads only experiment outputs. The identity-recovery summaries live in
`data/processed/` (git-ignored), so this module first snapshots them into
`outputs/identity-recovery/metrics/` (tracked): every reported number
then traces to a committed file.

Writes:
  outputs/identity-recovery/metrics/*.json            snapshot of identity summaries
  outputs/identity-recovery/tables/table10-identity-recovery.tex
  outputs/subject-level-intervals/tables/table11-subject-level-ci.tex
  outputs/008-nn-similarity-detector/tables/table12-nn-detector.tex
  outputs/009-brain-tumor-case-study/tables/table13-brain-tumor.tex
  outputs/007-cnn-kaggle-leakage/tables/table14-mcnemar.tex
  figures/fig15-crosslink-examples.{pdf,png}
  figures/fig16-detector-dose-response.{pdf,png}
  figures/fig17-cnn-accuracy.{pdf,png}
  figures/fig18-cnn-summary.{pdf,png}
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from leakaudit.reporting.latex_tables import write_booktabs_table
from leakaudit.reporting.style import COLORS, apply_style, savefig
from leakaudit.utils.paths import find_repo_root, resolve

_KAGGLE = "data/processed/kaggle_alzheimer_4class"
_MIRROR = "data/processed/kaggle_alzheimer_mirror_trainTest"
_ID_OUT = "outputs/identity-recovery"


def _fmt_ci(point, lo, hi, digits=3) -> str:
    return f"{point:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def snapshot_identity(root: Path) -> dict:
    """Copy the identity summaries into a tracked folder; return them."""
    out = resolve(f"{_ID_OUT}/metrics", root)
    out.mkdir(parents=True, exist_ok=True)
    sources = {
        "oasis_crosslink_summary.json": f"{_KAGGLE}/oasis_crosslink_summary.json",
        "subject_propagation_summary.json": f"{_KAGGLE}/subject_propagation_summary.json",
        "augmented_links_summary.json": f"{_KAGGLE}/augmented_links_summary.json",
        "mirror_crosslink_summary.json": f"{_MIRROR}/oasis_crosslink_summary.json",
    }
    loaded = {}
    for name, src in sources.items():
        path = resolve(src, root)
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing: run the identity pipeline (experiments/006-kaggle-subject-leakage/README.md)")
        shutil.copyfile(path, out / name)
        loaded[name.replace(".json", "")] = json.loads(path.read_text())
    # Shipped-split audit of the main corpus (named = train, indexed_export = test).
    links = pd.read_csv(resolve(f"{_KAGGLE}/oasis_crosslink.csv", root))
    inv = pd.read_csv(resolve(f"{_KAGGLE}/inventory.csv", root)).set_index("image_uid")
    links["kind"] = links["image_uid"].map(inv["filename_kind"])
    lk = links[links["linked"].astype(bool)]
    tr = set(lk.loc[lk["kind"] == "named", "linked_subject_id"])
    te = lk[lk["kind"] == "indexed_export"]
    per_subject = lk[lk["kind"].isin(["named", "indexed_export"])].groupby("linked_subject_id").size()
    shipped = {
        "n_train_images": int((lk["kind"] == "named").sum()),
        "n_test_images": int(len(te)),
        "n_subjects_in_both": len(tr & set(te["linked_subject_id"])),
        "n_test_images_with_subject_in_train": int(te["linked_subject_id"].isin(tr).sum()),
        "slices_per_subject_mode": int(per_subject.mode().iloc[0]),
        "z_min": int(lk["matched_slice_z"].min()),
        "z_max": int(lk["matched_slice_z"].max()),
        "subjects_by_cdr": {str(k): int(v) for k, v in lk.drop_duplicates("linked_subject_id")["cdr"].value_counts().items()},
    }
    (out / "main_corpus_shipped_split.json").write_text(json.dumps(shipped, indent=2))
    loaded["main_corpus_shipped_split"] = shipped
    return loaded


def table_identity(root: Path, s: dict) -> None:
    x, p, a, m = s["oasis_crosslink_summary"], s["subject_propagation_summary"], s["augmented_links_summary"], s["mirror_crosslink_summary"]
    agree = {r["subject_source"]: r for r in p["label_agreement_by_source"]}
    rows = [
        ["Slice match to OASIS-1 (originals)", f"{x['n_kaggle_images_queried']:,}", f"{x['n_linked']:,}",
         f"{x['n_distinct_linked_subjects']}", f"{x['n_label_agree']:,}/{x['n_label_checkable']:,}"],
        ["One-hop hash propagation", "", f"{agree['propagated']['n_checked']:,}", "",
         f"{agree['propagated']['n_agree']:,}/{agree['propagated']['n_checked']:,}"],
        ["Retrieval + NCC (augmented)", f"{a['n_queried']:,}", f"{a['n_linked']:,}",
         f"{a['n_distinct_subjects']}", f"{round(a['label_agreement_excluding_tuning'] * a['n_linked_excluding_tuning']):,}/{a['n_linked_excluding_tuning']:,}$^\\dagger$"],
        ["\\emph{Total (44{,}000 images)}", "", f"{p['n_with_subject_total']:,}", "200", ""],
        ["Slice match, $128{\\times}128$ mirror", f"{m['n_kaggle_images_queried']:,}", f"{m['n_linked']:,}",
         f"{m['n_distinct_linked_subjects']}", f"{m['n_label_agree']:,}/{m['n_label_checkable']:,}"],
    ]
    df = pd.DataFrame(rows, columns=["Signal", "Queried", "Linked", "Subjects", "Label = CDR class"])
    write_booktabs_table(
        df, resolve(f"{_ID_OUT}/tables/table10-identity-recovery.tex", root),
        caption="Recovering OASIS-1 subjects for Kaggle images. Labels are never used for matching; agreement of "
        "the Kaggle class with the class implied by the linked subject's CDR is an independent precision check. "
        "$^\\dagger$Excluding the 400-image sample on which the verification thresholds were chosen.",
        label="tab:identity-recovery", column_format="lrrrr",
    )


def table_subject_level(root: Path) -> None:
    q3 = pd.read_csv(resolve("outputs/003-yagis2021-reproduction/metrics/quantification.csv", root))
    q4 = pd.read_csv(resolve("outputs/004-multi-model-comparison/metrics/quantification_by_model.csv", root))
    s7 = pd.read_csv(resolve("outputs/007-cnn-kaggle-leakage/metrics/summary.csv", root), dtype={"label_mode": str}).set_index("label_mode")
    g7 = pd.read_csv(resolve("outputs/007-cnn-kaggle-leakage/metrics/summary_subject_level.csv", root), dtype={"label_mode": str}).set_index("label_mode")
    rows = []
    for sev in (0.75, 1.0):
        r = q3[q3["severity"] == sev].iloc[0]
        rows.append([f"Slice split, LR, pixel stats ($\\rho{{=}}{sev:g}$)", "AUROC", _fmt_ci(r.delta_inf_point, r.delta_inf_ci_low, r.delta_inf_ci_high),
                     f"[{r.group_delta_inf_lower:.3f}, {r.group_delta_inf_upper:.3f}]"])
    for model, name in (("logistic_regression", "LR"), ("random_forest", "RF")):
        r = q4[(q4["model"] == model) & (q4["severity"] == 1.0)].iloc[0]
        rows.append([f"Clinical features, {name} ($\\rho{{=}}1$)", "AUROC", _fmt_ci(r.delta_inf_point, r.delta_inf_ci_low, r.delta_inf_ci_high),
                     f"[{r.group_delta_inf_lower:.3f}, {r.group_delta_inf_upper:.3f}]"])
    t, gt = s7.loc["true"], g7.loc["true"]
    rows.append(["CNN, Kaggle originals, naive vs.\\ subject split", "accuracy", _fmt_ci(t.delta_inf_acc, t.delta_inf_acc_lo, t.delta_inf_acc_hi),
                 f"[{gt.group_delta_inf_lo:.3f}, {gt.group_delta_inf_hi:.3f}]"])
    df = pd.DataFrame(rows, columns=["Cell", "Metric", "$\\Delta_\\mathrm{inf}$ [seed-level CI]", "Subject-level CI"])
    write_booktabs_table(
        df, resolve("outputs/subject-level-intervals/tables/table11-subject-level-ci.tex", root),
        caption="Seed-level vs.\\ subject-level 95\\% BCa intervals for $\\Delta_\\mathrm{inf}$. Resampling seeds measures "
        "algorithmic variance only; resampling subjects (shared across seeds and arms) also reflects which patients were "
        "sampled. The slice-split cell at $\\rho{=}1$ excludes zero under the first and not under the second.",
        label="tab:subject-level-ci", column_format="llll",
    )


def table_nn_detector(root: Path) -> None:
    s = pd.read_csv(resolve("outputs/008-nn-similarity-detector/metrics/summary.csv", root))
    cal = json.loads(resolve("outputs/008-nn-similarity-detector/metrics/calibration.json", root).read_text())
    clean_fpr = s[(s["split_kind"] == "injected") & (s["arm"] == "clean")]["nn_flag_rate"].mean()
    rows = []
    for _, r in s[(s["split_kind"] == "injected") & (s["arm"] == "leaky")].sort_values("severity").iterrows():
        rows.append([f"{r.severity:g}", f"{r.nn_flag_rate:.2f}", f"{r.structural_flag_rate:.2f}"])
    rnd = s[s["split_kind"] == "random"].iloc[0]
    rows.append(["naive random split", f"{rnd.nn_flag_rate:.2f}", f"{rnd.structural_flag_rate:.2f}"])
    df = pd.DataFrame(rows, columns=["Fraction of subjects leaked ($\\rho$)", "Without ids (NN similarity)", "With recovered ids (structural)"])
    write_booktabs_table(
        df, resolve("outputs/008-nn-similarity-detector/tables/table12-nn-detector.tex", root),
        caption=f"Detection rates on the Kaggle originals, 20 evaluation seeds per row. The identity-free detector's threshold "
        f"({cal['threshold']:.4f}) is the {cal['quantile']:.0%} quantile of its statistic on clean splits from disjoint calibration "
        f"seeds; its false-positive rate on clean evaluation splits is {clean_fpr:.2f}.".replace("%", "\\%"),
        label="tab:nn-detector", column_format="lrr",
    )


def table_brain_tumor(root: Path) -> None:
    d = json.loads(resolve("outputs/009-brain-tumor-case-study/duplicates/metrics/summary.json", root).read_text())
    n = json.loads(resolve("outputs/009-brain-tumor-case-study/nn_similarity/metrics/nn_similarity_shipped_split.json", root).read_text())
    e, near = d["exact"], d["near"]
    by_cls = ", ".join(f"{k[:5]} {v}" for k, v in sorted(near["test_leak_by_class"].items(), key=lambda kv: -kv[1]))
    rows = [
        ["Test images duplicated in Training", f"{e['n_test_images_with_duplicate_in_train']:,}/{e['n_test_images']:,}",
         f"{near['n_test_images_with_duplicate_in_train']:,}/{near['n_test_images']:,} ({near['test_leak_fraction']:.1%})".replace("%", "\\%")],
        ["\\quad by class", "", by_cls],
        ["Duplicate groups crossing the split", f"{e['n_groups_crossing_split']}", f"{near['n_groups_crossing_split']}"],
        ["Groups with conflicting labels", f"{e['n_groups_with_conflicting_labels']}", f"{near['n_groups_with_conflicting_labels']}"],
        ["Identity-free detector (shipped split)", "",
         f"{n['shipped_verdict']} ({n['shipped_statistic']:.3f} vs.\\ {n['threshold']:.3f})"],
    ]
    df = pd.DataFrame(rows, columns=["", "Exact (SHA-256)", "Near (perceptual hash)"])
    write_booktabs_table(
        df, resolve("outputs/009-brain-tumor-case-study/tables/table13-brain-tumor.tex", root),
        caption=f"Case study: the Kaggle Brain Tumor MRI benchmark ({d['n_images']:,} images; shipped Training/Testing split). "
        "Near-duplicate figures use the perceptual-hash thresholds calibrated on Alzheimer's MRI.",
        label="tab:brain-tumor", column_format="lll",
    )


def table_mcnemar(root: Path) -> None:
    m = pd.read_csv(resolve("outputs/007-cnn-kaggle-leakage/metrics/mcnemar_heldout.csv", root), dtype={"label_mode": str})
    names = {"true": "true", "subject_random": "subject-random"}
    rows = [[names[r.label_mode], int(r.seed), int(r.mcnemar_a_only), int(r.mcnemar_b_only), f"{r.mcnemar_p:.4f}"]
            for r in m.sort_values(["label_mode", "seed"], ascending=[False, True]).itertuples()]
    df = pd.DataFrame(rows, columns=["Labels", "Seed", "Only leak model correct", "Only clean model correct", "Exact McNemar $p$"])
    write_booktabs_table(
        df, resolve("outputs/007-cnn-kaggle-leakage/tables/table14-mcnemar.tex", root),
        caption="Exact McNemar tests between the leak- and clean-trained ResNet-18 on the shared held-out subjects. "
        "Significant differences occur in both directions across seeds, so neither split yields a consistently better model "
        "on unseen patients.",
        label="tab:mcnemar", column_format="lrrrr",
    )


def fig_crosslink_examples(root: Path, seed: int = 0) -> None:
    from leakaudit.identity.build_oasis_crosslink import find_t88_volumes
    from leakaudit.identity.oasis_crosslink import slice_to_image
    from leakaudit.reproductions.yagis2021.analyze_format import load_analyze_volume

    links = pd.read_csv(resolve(f"{_KAGGLE}/oasis_crosslink.csv", root))
    inv = pd.read_csv(resolve(f"{_KAGGLE}/inventory.csv", root)).set_index("image_uid")
    raw = resolve("data/raw/kaggle_alzheimer_4class", root)
    vols = find_t88_volumes(resolve("data/raw/oasis1", root))
    lk = links[links["linked"].astype(bool) & links["image_uid"].map(inv["filename_kind"]).isin(["named", "indexed_export"])]
    classes = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]
    picks = [lk[lk["kaggle_class"] == c].sample(1, random_state=seed).iloc[0] for c in classes]

    apply_style()
    fig, axes = plt.subplots(2, 4, figsize=(9, 5.2))
    for j, row in enumerate(picks):
        kag = Image.open(raw / inv.loc[row.image_uid, "relative_path"]).convert("L")
        sl = slice_to_image(load_analyze_volume(vols[row.matched_volume_key]).data[:, :, int(row.matched_slice_z)])
        for i, (img, title) in enumerate(((kag, f"Kaggle: {row.kaggle_class}"),
                                          (sl, f"{row.matched_subject_id}, z={int(row.matched_slice_z)}\nCDR {row.cdr:g}, r={row.pixel_correlation:.3f}"))):
            ax = axes[i, j]
            ax.imshow(np.asarray(img), cmap="gray")
            ax.set_title(title, fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    savefig(fig, 15, "crosslink-examples")


def fig_detector_dose_response(root: Path) -> None:
    s = pd.read_csv(resolve("outputs/008-nn-similarity-detector/metrics/summary.csv", root))
    leaky = s[(s["split_kind"] == "injected") & (s["arm"] == "leaky")].sort_values("severity")
    fpr = s[(s["split_kind"] == "injected") & (s["arm"] == "clean")]["nn_flag_rate"].mean()
    apply_style()
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(leaky["severity"], leaky["structural_flag_rate"], marker="s", color=COLORS["blue"], label="structural (recovered ids)")
    ax.plot(leaky["severity"], leaky["nn_flag_rate"], marker="o", color=COLORS["vermillion"], label="NN similarity (no ids)")
    ax.axhline(fpr, ls="--", color="grey", lw=1, label=f"NN false-positive rate ({fpr:.2f})")
    ax.set_xscale("log")
    ax.set_xlabel("fraction of subjects leaked ($\\rho$)")
    ax.set_ylabel("detection rate")
    ax.set_ylim(-0.03, 1.05)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    savefig(fig, 16, "detector-dose-response")


def fig_cnn_accuracy(root: Path) -> None:
    t = pd.read_csv(resolve("outputs/007-cnn-kaggle-leakage/metrics/trials.csv", root), dtype={"label_mode": str})
    held = pd.read_csv(next(resolve("outputs/007-cnn-kaggle-leakage/predictions", root).glob("true_seed*_leak_T.csv")), dtype={"y_true": str})["y_true"]
    majority = held.value_counts(normalize=True).max()
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    for ax, mode, title in zip(axes, ("true", "subject_random"), ("true labels", "subject-level random labels")):
        x = np.arange(2)
        for k, (col, name, off) in enumerate((("R_acc", "own test fold (R)", -0.18), ("T_acc", "unseen subjects (T)", 0.18))):
            vals = [t[(t["label_mode"] == mode) & (t["arm"] == arm)][col] for arm in ("leak", "clean")]
            ax.bar(x + off, [v.mean() for v in vals], width=0.34, label=name, color=(COLORS["blue"], COLORS["orange"])[k], alpha=0.9)
            for xi, v in zip(x + off, vals):
                ax.scatter(np.full(len(v), xi), v, s=10, color="black", zorder=3)
        ax.axhline(majority, ls="--", color="grey", lw=1)
        ax.set_xticks(x, ["naive split", "subject split"])
        ax.set_title(title)
    axes[0].set_ylabel("accuracy")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[1].text(1.45, majority + 0.01, "majority class", fontsize=7, color="grey", ha="right")
    fig.tight_layout()
    savefig(fig, 17, "cnn-accuracy")


# (experiment, naive arm, label) for the summary figure; rows are skipped if an experiment has not been run.
SUMMARY_ROWS = (
    ("007-cnn-kaggle-leakage", "leak", "ResNet-18, 4 classes"),
    ("010-cnn-efficientnet-b0", "leak", "EfficientNet-B0, 4 classes"),
    ("013-cnn-strong-recipe", "leak", "ResNet-18 strong recipe, 4 classes"),
    ("011-cnn-kaggle-full-corpus", "leak", "ResNet-18, full 44k corpus"),
    ("012-cnn-slice-grouped-arm", "slice", "  ... copies of a slice kept together"),
    ("014-cnn-binary-task", "leak", "ResNet-18 strong recipe, binary"),
)


def fig_cnn_summary(root: Path) -> None:
    """Reported (naive own-fold) vs unseen-patient accuracy for every CNN setting."""
    rows = []
    for exp, arm, label in SUMMARY_ROWS:
        tp = resolve(f"outputs/{exp}/metrics/trials.csv", root)
        if not tp.exists():
            continue
        t = pd.read_csv(tp, dtype={"label_mode": str})
        t = t[t["label_mode"] == "true"]
        held_f = next(resolve(f"outputs/{exp}/predictions", root).glob(f"true_seed*_{arm}_T.csv"))
        majority = pd.read_csv(held_f, dtype={"y_true": str})["y_true"].value_counts(normalize=True).max()
        naive = t[t["arm"] == arm]
        clean = t[t["arm"] == "clean"]
        rows.append((label, naive["R_acc"], naive["T_acc"], clean["T_acc"] if len(clean) else None, majority))
    apply_style()
    fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(rows) + 1.1))
    for i, (label, r, tn, tc, maj) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([tn.mean(), r.mean()], [y, y], color=COLORS["vermillion"], lw=1.5, alpha=0.5, zorder=1)
        ax.plot([maj, maj], [y - 0.3, y + 0.3], color="grey", lw=1.2, zorder=1)
        for vals, kw in ((r, dict(color=COLORS["vermillion"], marker="o")),
                         (tn, dict(facecolor="white", edgecolor=COLORS["vermillion"], marker="o")),
                         (tc, dict(color=COLORS["blue"], marker="D"))):
            if vals is None:
                continue
            ax.errorbar(vals.mean(), y, xerr=[[vals.mean() - vals.min()], [vals.max() - vals.mean()]],
                        fmt="none", ecolor="black", elinewidth=0.8, capsize=2, zorder=2)
            ax.scatter(vals.mean(), y, s=46, zorder=3, linewidths=1.4, **kw)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_xlim(0.4, 1.02)
    ax.set_xlabel("accuracy (mean over seeds; whiskers: seed range)")
    handles = [
        plt.Line2D([], [], ls="none", marker="o", color=COLORS["vermillion"], label="naive split, own test fold (reported)"),
        plt.Line2D([], [], ls="none", marker="o", markerfacecolor="white", markeredgecolor=COLORS["vermillion"], label="naive split, unseen patients"),
        plt.Line2D([], [], ls="none", marker="D", color=COLORS["blue"], label="subject split, unseen patients"),
        plt.Line2D([], [], color="grey", lw=1.2, label="majority-class rate"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.22 - 0.02 * (6 - len(rows))), ncol=2, fontsize=8, frameon=False)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    savefig(fig, 18, "cnn-summary")


def main() -> None:
    root = find_repo_root()
    s = snapshot_identity(root)
    table_identity(root, s)
    table_subject_level(root)
    table_nn_detector(root)
    table_brain_tumor(root)
    table_mcnemar(root)
    fig_crosslink_examples(root)
    fig_detector_dose_response(root)
    fig_cnn_accuracy(root)
    fig_cnn_summary(root)
    print("summary artifacts written")


if __name__ == "__main__":
    main()
