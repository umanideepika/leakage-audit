"""Link augmented Kaggle copies to their source original (and so to an
OASIS-1 subject) when perceptual hashing cannot.

The Kaggle corpus's ~38,000 augmented images are small rotations, flips,
crops/zooms and intensity changes of the 6,400 originals. pHash is not
rotation-invariant, so fuzzy clustering (`fuzzy_clusters.py`) only reaches
some of them. This module uses retrieval plus verification:

  1. canonicalise  crop to the brain's bounding box (removes zoom and
                   translation), resize to 128x128
  2. retrieve      top-k originals by cosine similarity of frozen,
                   ImageNet-pretrained ResNet-18 embeddings
  3. verify        best normalised cross-correlation (NCC) between the
                   candidate original and the query under every variant in
                   {no flip, horizontal flip} x {rotations -20..+20 deg}
  4. decide        accept the best candidate's subject iff its NCC >=
                   `min_ncc` AND it beats the best candidate of any OTHER
                   subject by >= `min_margin`

Calibration (2026-11-15, see docs/decisions/0006):
- On 300 copies already resolved by hashing (known answer), the true
  subject's best NCC had median 0.994 and 5th percentile 0.963. The best
  other-subject NCC never exceeded 0.901.
- On a tuning sample of 400 unresolved copies, min_ncc=0.93 / min_margin=0.03
  accepted 281 with 100% label agreement.
Because the thresholds were chosen on that sample, `tuning_sample()`
reproduces it so reports can exclude it.

Labels are never used for matching; label-vs-CDR agreement is reported as an
independent precision check.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from PIL import Image

CANON_SIZE = 128
DEFAULT_ANGLES = tuple(np.arange(-20.0, 20.01, 2.5))
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

LINK_COLUMNS = (
    "image_uid",
    "matched_original_uid",
    "matched_subject_id",
    "ncc",
    "runner_up_other_subject_ncc",
    "margin",
    "embedding_rank",
    "linked",
)


@dataclass(frozen=True)
class AugmentedMatchConfig:
    top_k: int = 10
    min_ncc: float = 0.93
    min_margin: float = 0.03
    angles: tuple = DEFAULT_ANGLES
    foreground_threshold: int = 20  # pixel value separating brain from background


def canonicalize(img: Image.Image, threshold: int = 20) -> np.ndarray:
    """Grayscale, cropped to the bounding box of pixels > `threshold`,
    resized to CANON_SIZE x CANON_SIZE, float32 in [0, 255]."""
    g = img.convert("L")
    a = np.asarray(g)
    ys, xs = np.nonzero(a > threshold)
    if len(ys) >= 50:
        g = g.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    return np.asarray(g.resize((CANON_SIZE, CANON_SIZE), Image.BILINEAR), dtype=np.float32)


def _zscore_flat(arrs: np.ndarray) -> np.ndarray:
    """(n, H, W) -> (n, H*W) rows with zero mean and unit norm, so that a dot
    product of two rows is their Pearson correlation (NCC)."""
    flat = arrs.reshape(len(arrs), -1).astype(np.float64)
    flat = flat - flat.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return flat / norms


def transform_variants(canon: np.ndarray, angles=DEFAULT_ANGLES, threshold: int = 20) -> np.ndarray:
    """Every {flip} x {rotation} variant of a canonical image, each
    re-canonicalised (rotation changes the bounding box)."""
    img = Image.fromarray(np.clip(canon, 0, 255).astype(np.uint8))
    out = []
    for flip in (False, True):
        base = img.transpose(Image.FLIP_LEFT_RIGHT) if flip else img
        for ang in angles:
            out.append(canonicalize(base.rotate(float(ang), resample=Image.BILINEAR), threshold))
    return np.stack(out)


def embed(canon: np.ndarray, batch_size: int = 128, device: str = "cpu") -> np.ndarray:
    """L2-normalised 512-d ResNet-18 (ImageNet) features of canonical images."""
    import torch
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    out = []
    with torch.no_grad():
        for i in range(0, len(canon), batch_size):
            x = canon[i : i + batch_size] / 255.0
            x = np.repeat(x[:, None], 3, axis=1).astype(np.float32)
            x = (x - _IMAGENET_MEAN) / _IMAGENET_STD
            f = model(torch.from_numpy(x).to(device))
            out.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 512), dtype=np.float32)


def match_augmented(
    query_canon: np.ndarray,
    query_uids: list[str],
    query_emb: np.ndarray,
    orig_canon: np.ndarray,
    orig_uids: list[str],
    orig_subjects: list[str],
    orig_emb: np.ndarray,
    config: AugmentedMatchConfig = AugmentedMatchConfig(),
) -> pd.DataFrame:
    """Retrieve, verify and decide for every query (see module docstring)."""
    orig_flat = _zscore_flat(orig_canon)
    orig_subjects = np.asarray(orig_subjects)
    sims = query_emb @ orig_emb.T
    k = min(config.top_k, len(orig_uids))
    rows: dict[str, list] = {c: [] for c in LINK_COLUMNS}
    for i, uid in enumerate(query_uids):
        cand = np.argsort(-sims[i])[:k]
        variants = _zscore_flat(transform_variants(query_canon[i], config.angles, config.foreground_threshold))
        ncc = (variants @ orig_flat[cand].T).max(axis=0)  # best over variants, per candidate
        best_per_subject: dict[str, tuple[float, int]] = {}
        for rank, (j, score) in enumerate(zip(cand, ncc)):
            s = orig_subjects[j]
            if s not in best_per_subject or score > best_per_subject[s][0]:
                best_per_subject[s] = (float(score), rank)
        ranked = sorted(best_per_subject.items(), key=lambda kv: -kv[1][0])
        best_subject, (best_ncc, best_rank) = ranked[0]
        runner_up = ranked[1][1][0] if len(ranked) > 1 else -1.0
        best_j = cand[best_rank]
        rows["image_uid"].append(uid)
        rows["matched_original_uid"].append(orig_uids[best_j])
        rows["matched_subject_id"].append(str(best_subject))
        rows["ncc"].append(round(best_ncc, 5))
        rows["runner_up_other_subject_ncc"].append(round(runner_up, 5))
        rows["margin"].append(round(best_ncc - runner_up, 5))
        rows["embedding_rank"].append(int(best_rank))
        rows["linked"].append(bool(best_ncc >= config.min_ncc and best_ncc - runner_up >= config.min_margin))
    return pd.DataFrame(rows, columns=list(LINK_COLUMNS))


def tuning_sample(unresolved_uids: pd.Series, n: int = 400, seed: int = 0) -> set:
    """The sample the thresholds were chosen on (2026-11-15). Exclude it
    when reporting precision.

    `unresolved_uids` must be in `subject_assignments.csv` row order,
    restricted to rows with no subject and filename_kind in {uuid,
    augmented_unresolvable, augmented_resolvable}: that is exactly how the
    calibration sample was drawn. Do not sort: a different order selects a
    different sample."""
    s = pd.Series(list(unresolved_uids))
    return set(s.sample(min(n, len(s)), random_state=seed))
