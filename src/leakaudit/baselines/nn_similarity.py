"""Identity-free leakage detector based on nearest-train-neighbour similarity.

The structural detector needs a grouping key, which most public imaging
benchmarks lack. This one needs none: if test images have near-copies in
training (adjacent slices of the same patient, augmented duplicates), their
nearest training neighbour in embedding space is unusually close.

  statistic(split) = mean over test images of the max cosine similarity to
                     any training image (L2-normalised embeddings)
  threshold        = the `quantile` of that statistic over clean
                     (group-respecting) calibration splits, so FPR is about
                     1 - quantile
  verdict          = "leaky" iff statistic > threshold

Calibration seeds are disjoint from evaluation seeds. The detector can be
fooled when distinct subjects look alike or when few records leak; experiment
008 measures this across leakage severities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def nearest_train_similarity(embeddings: np.ndarray, fold: np.ndarray, batch: int = 2048) -> np.ndarray:
    """Per test record, the max cosine similarity to any train record.

    `embeddings` must have L2-normalised rows; `fold` holds "train"/"test".
    """
    fold = np.asarray(fold)
    train, test = embeddings[fold == "train"], embeddings[fold == "test"]
    if len(train) == 0 or len(test) == 0:
        raise ValueError("split needs both train and test records")
    out = np.empty(len(test))
    for i in range(0, len(test), batch):
        out[i : i + batch] = (test[i : i + batch] @ train.T).max(axis=1)
    return out


def split_statistic(embeddings: np.ndarray, fold: np.ndarray) -> float:
    return float(nearest_train_similarity(embeddings, fold).mean())


def calibrate_threshold(clean_statistics: list[float], quantile: float = 0.95) -> float:
    if len(clean_statistics) < 5:
        raise ValueError("need at least 5 clean calibration splits")
    return float(np.quantile(np.asarray(clean_statistics), quantile))


def nn_similarity_verdict(statistic: float, threshold: float) -> str:
    return "leaky" if statistic > threshold else "clean"


def fold_array(split: pd.Series, uids: list[str]) -> np.ndarray:
    """Align a fold Series (indexed by image_uid) to the embedding row order."""
    aligned = split.reindex(uids)
    if aligned.isna().any():
        raise ValueError(f"{int(aligned.isna().sum())} records have no fold")
    return aligned.to_numpy()
