"""End-to-end check of the feature and model code on both real datasets.

    python -m leakaudit.models.run_real_data_validation

Fits `StandardScaler` + `LogisticRegressionModel` with a plain random split
(no registry, D_ref or arms involved).

- OASIS-1: CDR > 0 from Age/eTIV/nWBV/ASF, on the 235 clinical rows with a
  non-null CDR.
- Kaggle: the 4-class label from whole-image pixel statistics. These
  features are weak; the point is to run decode, extract, fit and score over
  the full 44,000-image corpus.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from leakaudit.features.image_features import PIXEL_FEATURE_COLUMNS, extract_pixel_features
from leakaudit.features.transforms import StandardScaler
from leakaudit.models.classifier import LogisticRegressionModel
from leakaudit.models.pipeline import fit_and_score
from leakaudit.utils.config import load_yaml
from leakaudit.utils.paths import find_repo_root, resolve

_SEED = 0
_TEST_FRACTION = 0.2
_OASIS_FEATURE_COLS = ("Age", "eTIV", "nWBV", "ASF")


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _split(frame: pd.DataFrame, test_fraction: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    shuffled = frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n_test = int(len(shuffled) * test_fraction)
    return shuffled.iloc[n_test:].reset_index(drop=True), shuffled.iloc[:n_test].reset_index(drop=True)


def validate_oasis(root: Path) -> dict:
    cfg = load_yaml(resolve("configs/data/oasis1.yaml", root))
    processed_dir = resolve(cfg["processed_dir"], root)
    clinical = pd.read_csv(processed_dir / "clinical_metadata.csv")

    labeled = clinical.loc[clinical["CDR"].notna()].copy()
    labeled["demented"] = (labeled["CDR"] > 0).astype(int)
    train, test = _split(labeled, _TEST_FRACTION, _SEED)

    score = fit_and_score(
        transform=StandardScaler(feature_cols=_OASIS_FEATURE_COLS),
        model_factory=lambda: LogisticRegressionModel(seed=_SEED),
        train_data=train,
        test_data=test,
        record_id_col="session_uid",
        label_col="demented",
        metric="auroc",
        positive_label=1,
    )
    return {
        "dataset_name": "oasis1",
        "task": "demented (CDR>0) vs not, from Age/eTIV/nWBV/ASF",
        "metric": "auroc",
        "n_train": len(train),
        "n_test": len(test),
        "score": score,
    }


def validate_kaggle(root: Path) -> dict:
    cfg = load_yaml(resolve("configs/data/kaggle_alzheimer_4class.yaml", root))
    processed_dir = resolve(cfg["processed_dir"], root)
    raw_dir = resolve(cfg["raw_dir"], root)
    inventory = pd.read_csv(processed_dir / "inventory.csv")

    records = []
    for _, row in inventory.iterrows():
        features = extract_pixel_features(raw_dir / row["relative_path"])
        features["image_uid"] = row["image_uid"]
        features["class_label"] = row["class_label"]
        records.append(features)
    features_df = pd.DataFrame(records)
    _write_csv(features_df, processed_dir / "pixel_features.csv")

    train, test = _split(features_df, _TEST_FRACTION, _SEED)
    score = fit_and_score(
        transform=StandardScaler(feature_cols=PIXEL_FEATURE_COLUMNS),
        model_factory=lambda: LogisticRegressionModel(seed=_SEED, max_iter=1000),
        train_data=train,
        test_data=test,
        record_id_col="image_uid",
        label_col="class_label",
        metric="macro_f1",
    )
    return {
        "dataset_name": "kaggle_alzheimer_4class",
        "task": "4-class severity from whole-image pixel statistics",
        "metric": "macro_f1",
        "n_train": len(train),
        "n_test": len(test),
        "score": score,
    }


def main() -> None:
    root = find_repo_root()
    results = [validate_oasis(root), validate_kaggle(root)]

    for r in results:
        print(f"[{r['dataset_name']}] {r['task']}: {r['metric']}={r['score']:.4f} (n_train={r['n_train']}, n_test={r['n_test']})")

    _write_csv(pd.DataFrame(results), resolve("data/processed/m5_real_data_validation.csv", root))


if __name__ == "__main__":
    main()
