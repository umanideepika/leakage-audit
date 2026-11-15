import numpy as np
import pandas as pd
import pytest
from PIL import Image
from scipy.ndimage import gaussian_filter

from leakaudit.identity.augmented_matching import (
    CANON_SIZE,
    AugmentedMatchConfig,
    canonicalize,
    match_augmented,
    transform_variants,
    tuning_sample,
)
from leakaudit.identity.build_subject_propagation import apply_augmented_links


def _brain(seed, size=(208, 176)):
    """Textured ellipse on a black background: a stand-in for an axial slice."""
    rng = np.random.default_rng(seed)
    tex = gaussian_filter(rng.normal(size=size), 3)
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    yy, xx = np.mgrid[: size[0], : size[1]]
    mask = ((yy - size[0] / 2) / (size[0] * 0.42)) ** 2 + ((xx - size[1] / 2) / (size[1] * 0.40)) ** 2 < 1
    return Image.fromarray((mask * (60 + 180 * tex)).astype(np.uint8))


def _augment(img, angle=8.0, flip=True, zoom_to=(200, 190), brightness=1.1):
    out = img.transpose(Image.FLIP_LEFT_RIGHT) if flip else img
    out = out.rotate(angle, resample=Image.BILINEAR).resize(zoom_to, Image.BILINEAR)
    return Image.fromarray(np.clip(np.asarray(out, dtype=float) * brightness, 0, 255).astype(np.uint8))


def test_canonicalize_crops_to_brain_and_resizes():
    c = canonicalize(_brain(0))
    assert c.shape == (CANON_SIZE, CANON_SIZE) and c.dtype == np.float32
    # after cropping, the brain touches all four edges
    assert c[CANON_SIZE // 2, 0] > 20 or c[CANON_SIZE // 2, 1] > 20
    blank = canonicalize(Image.new("L", (50, 40)))
    assert blank.shape == (CANON_SIZE, CANON_SIZE)


def test_transform_variants_count():
    angles = (-10.0, 0.0, 10.0)
    assert transform_variants(canonicalize(_brain(0)), angles).shape == (2 * 3, CANON_SIZE, CANON_SIZE)


def _setup(n_subjects=6, slices=2):
    orig_imgs, uids, subjects = [], [], []
    for s in range(n_subjects):
        for k in range(slices):
            orig_imgs.append(_brain(100 * s + k))
            uids.append(f"o{s}_{k}")
            subjects.append(f"S{s}")
    orig_canon = np.stack([canonicalize(i) for i in orig_imgs])
    # embeddings: identity-like so retrieval returns every original as a candidate
    orig_emb = np.eye(len(uids), dtype=np.float32)
    return orig_imgs, orig_canon, uids, subjects, orig_emb


def test_augmented_copy_links_to_its_source_subject():
    orig_imgs, orig_canon, uids, subjects, orig_emb = _setup()
    queries = {"q_aug": _augment(orig_imgs[5]), "q_noise": Image.fromarray(np.random.default_rng(1).integers(0, 255, (190, 200)).astype(np.uint8))}
    q_canon = np.stack([canonicalize(i) for i in queries.values()])
    q_emb = np.ones((2, len(uids)), dtype=np.float32)  # uninformative: verification must decide
    out = match_augmented(q_canon, list(queries), q_emb, orig_canon, uids, subjects, orig_emb,
                          AugmentedMatchConfig(top_k=len(uids))).set_index("image_uid")
    assert out.loc["q_aug", "linked"] and out.loc["q_aug", "matched_subject_id"] == subjects[5]
    assert out.loc["q_aug", "matched_original_uid"] == uids[5]
    assert out.loc["q_aug", "ncc"] > 0.93 and out.loc["q_aug", "margin"] >= 0.03
    assert not out.loc["q_noise", "linked"]


def test_margin_rule_rejects_ambiguous_match():
    orig_imgs, orig_canon, uids, subjects, orig_emb = _setup(n_subjects=2, slices=1)
    # two different subjects with the SAME image: perfectly ambiguous
    orig_canon[1] = orig_canon[0]
    q = np.stack([canonicalize(_augment(orig_imgs[0], angle=0, flip=False))])
    out = match_augmented(q, ["q"], np.ones((1, 2), np.float32), orig_canon, uids, subjects, orig_emb,
                          AugmentedMatchConfig(top_k=2))
    assert out.loc[0, "ncc"] > 0.93 and out.loc[0, "margin"] < 0.03 and not out.loc[0, "linked"]


def test_tuning_sample_is_order_sensitive_and_deterministic():
    uids = pd.Series([f"u{i}" for i in range(1000)])
    a = tuning_sample(uids, n=50, seed=0)
    assert a == tuning_sample(uids, n=50, seed=0) and len(a) == 50
    assert a != tuning_sample(uids[::-1].reset_index(drop=True), n=50, seed=0)


def test_apply_augmented_links_never_overrides_existing_subjects():
    assignments = pd.DataFrame({
        "image_uid": ["d", "p", "u", "c", "x"],
        "subject_id": ["S1", "S2", None, None, None],
        "subject_source": ["direct", "propagated", "unresolved", "conflict", "unresolved"],
    })
    links = pd.DataFrame({"image_uid": ["d", "p", "u", "c", "x"], "matched_subject_id": ["S9"] * 5,
                          "linked": [True, True, True, True, False]})
    out, n = apply_augmented_links(assignments, links)
    out = out.set_index("image_uid")
    assert n == 2
    assert out.loc["d", "subject_id"] == "S1" and out.loc["p", "subject_id"] == "S2"
    assert out.loc["u", "subject_source"] == "augmented_match" and out.loc["c", "subject_id"] == "S9"
    assert pd.isna(out.loc["x", "subject_id"]) and out.loc["x", "subject_source"] == "unresolved"
