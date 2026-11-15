"""Cross-corpus re-linking: recover OASIS-1 subject ids for Kaggle images.

Finding that motivates this module: the Kaggle corpus's 176x208 "original"
images have the exact in-plane size of OASIS-1's atlas-registered,
brain-masked, gain-field-corrected volumes
(`PROCESSED/MPRAGE/T88_111/*_t88_masked_gfc.img`, 176x208x176). An
exploratory probe on OASIS-1 disc 1 found that a Kaggle original either
matches one transposed axial slice of one such volume almost exactly (256-bit
pHash distance 0-4) or matches nothing (distance >= 35), with no values in
between. Every matched image's Kaggle class label agreed with the matched
subject's OASIS CDR (41/41).

Pipeline (pure computation; `build_oasis_crosslink.py` is the CLI):

    OASIS volumes -> build_slice_index()   one pHash + dHash per axial slice
    Kaggle images -> match_images()        nearest slice by pHash Hamming
                                           distance (vectorised), plus the
                                           nearest slice of any OTHER subject
                  -> decide_links()        threshold + margin rule
    validation    -> label_agreement()     Kaggle class vs OASIS CDR
                     pixel_correlation()   raw pixel agreement at the match

The link decision uses only hash distances. Label agreement and pixel
correlation are independent checks reported next to it and are never used to
choose the match, so they remain valid evidence about its precision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image

from leakaudit.identity.perceptual_hash import compute_dhash, compute_phash

HASH_SIZE = 16  # 256-bit hashes
HASH_BYTES = HASH_SIZE * HASH_SIZE // 8  # 32

# CDR -> Kaggle class. The Kaggle class names correspond to OASIS CDR levels;
# used only for validation, never for matching.
CDR_TO_KAGGLE_CLASS = {
    0.0: "NonDemented",
    0.5: "VeryMildDemented",
    1.0: "MildDemented",
    2.0: "ModerateDemented",
}

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)

MATCH_COLUMNS = (
    "image_uid",
    "matched_subject_id",
    "matched_volume_key",
    "matched_slice_z",
    "phash_distance",
    "dhash_distance",
    "runner_up_other_subject_distance",
    "margin",
)


def slice_to_image(axial_slice: np.ndarray) -> Image.Image:
    """One axial slice (x, y) of a T88 volume -> the 8-bit image layout the
    Kaggle originals use (height 208, width 176): transpose, then scale by the
    slice maximum. The probe found plain transposition to be the only
    orientation that matched; perceptual hashes are insensitive to the global
    intensity scaling, so the exact Kaggle export scaling need not be known."""
    a = np.asarray(axial_slice, dtype=np.float64).T
    hi = a.max()
    u8 = np.zeros(a.shape, dtype=np.uint8) if hi <= 0 else np.clip(a / hi * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(u8)


def _hash_bytes(h: int) -> np.ndarray:
    return np.frombuffer(int(h).to_bytes(HASH_BYTES, "big"), dtype=np.uint8)


def _image_hashes(img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    return _hash_bytes(compute_phash(img, HASH_SIZE)), _hash_bytes(compute_dhash(img, HASH_SIZE))


def _distances(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Hamming distance from one 32-byte hash to every row of an (n, 32) matrix."""
    return _POPCOUNT[np.bitwise_xor(matrix, query)].sum(axis=1)


@dataclass
class SliceIndex:
    subject_ids: np.ndarray  # (n,) subject id per indexed slice
    volume_keys: np.ndarray  # (n,) which volume (e.g. session) the slice came from
    slice_z: np.ndarray  # (n,) axial index within that volume
    phash: np.ndarray  # (n, 32) uint8
    dhash: np.ndarray  # (n, 32) uint8

    def __len__(self) -> int:
        return len(self.subject_ids)


def build_slice_index(
    volumes: dict[str, np.ndarray] | Iterable[tuple[str, str, np.ndarray]], min_nonzero_fraction: float = 0.01
) -> SliceIndex:
    """Hash every axial slice of every volume.

    `volumes` is either a dict {subject_id: volume} or any iterable of
    (subject_id, volume_key, volume) triples. A generator keeps only one
    volume in memory at a time (all of OASIS-1 is ~5 GB). One subject may
    contribute several volumes (e.g. a repeat MR2 session); `volume_key`
    tells them apart. Slices that are almost empty (< `min_nonzero_fraction`
    non-zero pixels) are skipped: they all hash alike and would only create
    spurious near-ties."""
    if isinstance(volumes, dict):
        volumes = ((sid, sid, vol) for sid, vol in sorted(volumes.items()))
    subj, keys, zs, ph, dh = [], [], [], [], []
    for subject_id, volume_key, vol in volumes:
        if vol.ndim != 3:
            raise ValueError(f"{volume_key}: expected a 3-D volume, got shape {vol.shape}")
        for z in range(vol.shape[2]):
            sl = vol[:, :, z]
            if np.count_nonzero(sl) < min_nonzero_fraction * sl.size:
                continue
            p, d = _image_hashes(slice_to_image(sl))
            subj.append(subject_id)
            keys.append(volume_key)
            zs.append(z)
            ph.append(p)
            dh.append(d)
    if not subj:
        raise ValueError("no non-empty slices to index")
    return SliceIndex(np.array(subj), np.array(keys), np.array(zs), np.vstack(ph), np.vstack(dh))


def match_images(images: dict[str, Image.Image], index: SliceIndex) -> pd.DataFrame:
    """Nearest indexed slice per image by pHash distance, with that slice's
    dHash distance and the distance to the nearest slice of a *different*
    subject (`margin` = runner-up minus best; large margin = unambiguous)."""
    unique_subjects = np.unique(index.subject_ids)
    rows: dict[str, list] = {c: [] for c in MATCH_COLUMNS}
    for uid, img in images.items():
        p, d = _image_hashes(img)
        dist = _distances(p, index.phash)
        best = int(np.argmin(dist))
        best_subject = index.subject_ids[best]
        if len(unique_subjects) > 1:
            runner_up = int(dist[index.subject_ids != best_subject].min())
        else:
            runner_up = HASH_BYTES * 8  # no other subject to confuse it with
        rows["image_uid"].append(uid)
        rows["matched_subject_id"].append(str(best_subject))
        rows["matched_volume_key"].append(str(index.volume_keys[best]))
        rows["matched_slice_z"].append(int(index.slice_z[best]))
        rows["phash_distance"].append(int(dist[best]))
        rows["dhash_distance"].append(int(_distances(d, index.dhash[best : best + 1])[0]))
        rows["runner_up_other_subject_distance"].append(runner_up)
        rows["margin"].append(runner_up - int(dist[best]))
    return pd.DataFrame(rows, columns=list(MATCH_COLUMNS))


def decide_links(matches: pd.DataFrame, max_phash_distance: int = 12, min_margin: int = 10) -> pd.DataFrame:
    """Adds `linked`: the match is accepted iff it is close in absolute terms
    AND clearly closer than any other subject. Unlinked rows keep their
    nearest-match columns for inspection, but `linked_subject_id` is null."""
    out = matches.copy()
    out["linked"] = (out["phash_distance"] <= max_phash_distance) & (out["margin"] >= min_margin)
    out["linked_subject_id"] = out["matched_subject_id"].where(out["linked"])
    return out


def label_agreement(
    links: pd.DataFrame, kaggle_class: pd.Series, cdr_by_subject: pd.Series
) -> pd.DataFrame:
    """Per linked image: its Kaggle class, the class implied by the linked
    subject's CDR, and whether they agree. `kaggle_class` is indexed by
    image_uid, `cdr_by_subject` by subject id. Subjects with no CDR are kept
    with `cdr_class` null (they cannot confirm or refute the link)."""
    linked = links[links["linked"]].copy()
    linked["kaggle_class"] = linked["image_uid"].map(kaggle_class)
    linked["cdr"] = linked["linked_subject_id"].map(cdr_by_subject)
    linked["cdr_class"] = linked["cdr"].map(CDR_TO_KAGGLE_CLASS)
    linked["label_agrees"] = linked["kaggle_class"] == linked["cdr_class"]
    linked.loc[linked["cdr_class"].isna(), "label_agrees"] = pd.NA
    return linked[["image_uid", "linked_subject_id", "kaggle_class", "cdr", "cdr_class", "label_agrees"]]


def pixel_correlation(img: Image.Image, axial_slice: np.ndarray) -> float:
    """Pearson correlation between an image's grayscale pixels and the
    re-rendered matched slice, over the slice's in-brain (non-zero) voxels
    only. Near 1.0 means the same slice up to intensity scaling and JPEG
    compression.

    Restricting to the brain mask matters: every T88 volume sits in the same
    atlas space with a zeroed background, so a whole-image correlation is
    dominated by the shared mask shape and stays high (~0.9) even between
    different subjects. If the image was resized (e.g. a 128x128 mirror), the
    rendered slice and its mask are resized to the image's size first. NaN
    if either side is constant inside the mask."""
    a = np.asarray(img.convert("L"), dtype=np.float64)
    rendered = slice_to_image(axial_slice)
    mask = Image.fromarray((np.asarray(axial_slice).T > 0).astype(np.uint8) * 255)
    if rendered.size != img.size:
        rendered = rendered.resize(img.size, Image.BILINEAR)
        mask = mask.resize(img.size, Image.NEAREST)
    b = np.asarray(rendered, dtype=np.float64)
    inside = np.asarray(mask) > 0
    a, b = a[inside], b[inside]
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])
