"""Identity-free leakage detector: nearest-train-neighbour similarity.

The structural detector (`audits/structural.py`) needs a grouping key. Most
public imaging benchmarks ship without one. This baseline needs none: if
test images have near-copies (same patient's adjacent slices, augmented
duplicates) in training, their nearest training neighbour in an embedding
space is unusually close.

  statistic(split) = mean over test images of max cosine similarity to any
                     training image (embeddings L2-normalised)
  threshold        = the `quantile` of that statistic over CLEAN calibration
                     splits (group-respecting), so FPR ~ 1 - quantile by
                     construction
  verdict          = "leaky" iff statistic > threshold

The threshold is calibrated on clean splits from seeds disjoint from the
evaluation seeds. That is the held-out threshold-tuning the old
anomaly-threshold baseline (`anomaly_threshold.py`) did not meet.

It is a heuristic: a dataset whose distinct subjects look alike, or a
leaky split whose leaked records are few, can fool it. That is exactly what
the severity sweep in experiment 008 measures.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def nearest_train_similarity(embeddings: np.ndarray, fold: np.ndarray, batch: int = 2048) -> np.ndarray:
    """Per test record: max cosine similarity to any train record.
    `embeddings` must be L2-normalised rows; `fold` holds "train"/"test"."""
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
