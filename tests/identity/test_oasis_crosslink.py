import io
import json
import struct

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from scipy.ndimage import gaussian_filter

from leakaudit.identity.build_oasis_crosslink import cdr_by_subject, find_t88_volumes, run
from leakaudit.identity.oasis_crosslink import (
    build_slice_index,
    decide_links,
    label_agreement,
    match_images,
    pixel_correlation,
    slice_to_image,
)

SHAPE = (44, 52, 30)  # small stand-in for 176x208x176, same aspect


def _volume(seed: int) -> np.ndarray:
    """Smooth random 3-D field inside an ellipsoidal 'brain' mask: adjacent
    slices are similar (like real anatomy), different seeds are not."""
    rng = np.random.default_rng(seed)
    field = gaussian_filter(rng.normal(size=SHAPE), sigma=(3, 3, 1.5))
    xx, yy, zz = np.meshgrid(*(np.linspace(-1, 1, n) for n in SHAPE), indexing="ij")
    mask = (xx**2 + yy**2 + zz**2) < 0.9
    vol = (field - field.min()) / (field.max() - field.min()) * 3000 * mask
    return vol.astype(">i2")


def _kaggle_like(vol: np.ndarray, z: int, quality: int = 85) -> Image.Image:
    """What the Kaggle export plausibly did: render the slice, rescale
    intensity, JPEG-encode."""
    img = slice_to_image(vol[:, :, z])
    arr = np.clip(np.asarray(img, dtype=float) * 0.9 + 8, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("L")


@pytest.fixture
def volumes():
    return {f"OAS1_000{i}": _volume(seed=i) for i in range(1, 5)}


def test_slice_to_image_matches_kaggle_layout(volumes):
    img = slice_to_image(volumes["OAS1_0001"][:, :, 15])
    assert img.size == (SHAPE[0], SHAPE[1])  # PIL size is (width, height) = (x, y) after transpose
    assert img.mode == "L"


def test_index_skips_empty_slices():
    vol = np.zeros(SHAPE, dtype=">i2")
    vol[:, :, 10] = _volume(1)[:, :, 15]
    index = build_slice_index({"OAS1_0001": vol})
    assert len(index) == 1 and index.slice_z.tolist() == [10]
    with pytest.raises(ValueError, match="no non-empty"):
        build_slice_index({"OAS1_0001": np.zeros(SHAPE, dtype=">i2")})


def test_reencoded_slice_links_to_the_right_subject_and_slice(volumes):
    index = build_slice_index(volumes)
    images = {
        "k_a": _kaggle_like(volumes["OAS1_0002"], 14),
        "k_b": _kaggle_like(volumes["OAS1_0004"], 18),
        "noise": Image.fromarray(np.random.default_rng(0).integers(0, 255, (SHAPE[1], SHAPE[0])).astype(np.uint8)),
    }
    links = decide_links(match_images(images, index)).set_index("image_uid")

    assert links.loc["k_a", "linked"] and links.loc["k_a", "linked_subject_id"] == "OAS1_0002"
    assert abs(links.loc["k_a", "matched_slice_z"] - 14) <= 1  # adjacent slices may tie
    assert links.loc["k_b", "linked_subject_id"] == "OAS1_0004"
    assert links.loc["k_a", "margin"] >= 10
    assert not links.loc["noise", "linked"]
    assert pd.isna(links.loc["noise", "linked_subject_id"])


def test_margin_uses_other_subjects_only(volumes):
    """A repeat session of the same subject must not count as a rival."""
    triples = [(sid, sid + "_MR1", vol) for sid, vol in sorted(volumes.items())]
    triples.append(("OAS1_0002", "OAS1_0002_MR2", volumes["OAS1_0002"]))  # identical repeat session
    index = build_slice_index(iter(triples))
    links = match_images({"k": _kaggle_like(volumes["OAS1_0002"], 14)}, index)
    assert links.loc[0, "matched_subject_id"] == "OAS1_0002"
    assert links.loc[0, "margin"] >= 10


def test_single_subject_index_has_maximal_runner_up(volumes):
    index = build_slice_index({"OAS1_0001": volumes["OAS1_0001"]})
    links = match_images({"k": _kaggle_like(volumes["OAS1_0001"], 12)}, index)
    assert links.loc[0, "runner_up_other_subject_distance"] == 256


def test_decide_links_thresholds():
    m = pd.DataFrame(
        {"image_uid": ["a", "b", "c"], "matched_subject_id": ["s1", "s2", "s3"],
         "phash_distance": [3, 3, 20], "margin": [40, 5, 40]}
    )
    out = decide_links(m, max_phash_distance=12, min_margin=10).set_index("image_uid")
    assert out["linked"].tolist() == [True, False, False]  # b ambiguous, c too far
    assert out.loc["a", "linked_subject_id"] == "s1" and pd.isna(out.loc["b", "linked_subject_id"])


def test_label_agreement_handles_mismatch_and_missing_cdr():
    links = pd.DataFrame(
        {"image_uid": ["a", "b", "c", "d"], "linked": [True, True, True, False],
         "linked_subject_id": ["s1", "s2", "s3", None]}
    )
    kaggle_class = pd.Series({"a": "NonDemented", "b": "NonDemented", "c": "MildDemented", "d": "NonDemented"})
    cdr = pd.Series({"s1": 0.0, "s2": 0.5})  # s3 has no CDR
    out = label_agreement(links, kaggle_class, cdr).set_index("image_uid")
    assert out.loc["a", "label_agrees"] is True or out.loc["a", "label_agrees"] == True  # noqa: E712
    assert out.loc["b", "label_agrees"] == False  # noqa: E712
    assert pd.isna(out.loc["c", "label_agrees"])
    assert "d" not in out.index


def test_pixel_correlation_high_for_match_low_for_other(volumes):
    vol = volumes["OAS1_0003"]
    img = _kaggle_like(vol, 15)
    assert pixel_correlation(img, vol[:, :, 15]) > 0.98
    # In-mask only: the shared atlas-space brain mask alone gave ~0.92 here
    # before the correlation was restricted to in-brain voxels.
    assert pixel_correlation(img, volumes["OAS1_0001"][:, :, 15]) < 0.5
    assert np.isnan(pixel_correlation(img, np.zeros((5, 5))))


# --------------------------------------------------------------------------
# CLI end to end on a fake repo
# --------------------------------------------------------------------------


def _write_analyze(img_path, data):
    hdr = bytearray(348)
    struct.pack_into(">i", hdr, 0, 348)
    struct.pack_into(">8h", hdr, 40, 4, *data.shape, 1, 0, 0, 0)
    struct.pack_into(">h", hdr, 70, 4)
    struct.pack_into(">h", hdr, 72, 16)
    struct.pack_into(">8f", hdr, 76, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img_path.with_suffix(".hdr").write_bytes(bytes(hdr))
    img_path.write_bytes(data.astype(">i2").tobytes(order="F"))


def test_cli_run_end_to_end(tmp_path, volumes, monkeypatch):
    root = tmp_path / "repo"
    (root / "configs" / "data").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname='fake'\n")
    (root / "configs/data/kaggle_alzheimer_4class.yaml").write_text(
        "dataset_name: kaggle_alzheimer_4class\nraw_dir: data/raw/kaggle\nprocessed_dir: data/processed/kaggle\n"
    )
    (root / "configs/data/oasis1.yaml").write_text(
        "dataset_name: oasis1\nraw_dir: data/raw/oasis1\nprocessed_dir: data/processed/oasis1\n"
        "clinical_xlsx_name: oasis_cross-sectional.xlsx\n"
    )
    oasis_raw = root / "data/raw/oasis1"
    for sid, vol in volumes.items():
        _write_analyze(oasis_raw / f"{sid}_MR1/PROCESSED/MPRAGE/T88_111/{sid}_MR1_mpr_n4_anon_111_t88_masked_gfc.img", vol)
    pd.DataFrame(
        {"ID": [f"{s}_MR1" for s in volumes], "CDR": [0.0, 0.5, 1.0, np.nan]}
    ).to_excel(oasis_raw / "oasis_cross-sectional.xlsx", index=False)

    kaggle_raw = root / "data/raw/kaggle"
    rows = []
    for uid, sid, z, cls in [("u1", "OAS1_0001", 12, "NonDemented"), ("u2", "OAS1_0003", 16, "MildDemented"),
                             ("u3", "OAS1_0002", 14, "NonDemented")]:  # u3: wrong label on purpose
        rel = f"{cls}/{uid}.jpg"
        (kaggle_raw / cls).mkdir(parents=True, exist_ok=True)
        _kaggle_like(volumes[sid], z).save(kaggle_raw / rel)
        rows.append((uid, rel, cls, True, SHAPE[0], SHAPE[1]))
    processed = root / "data/processed/kaggle"
    processed.mkdir(parents=True)
    pd.DataFrame(rows, columns=["image_uid", "relative_path", "class_label", "decodable", "width", "height"]).to_csv(
        processed / "inventory.csv", index=False
    )

    assert set(find_t88_volumes(oasis_raw)) == {f"{s}_MR1" for s in volumes}

    # The CLI filters to 176x208 by default; this fixture uses smaller volumes.
    summary = run(root, max_phash_distance=12, min_margin=10, all_sizes=True)
    assert summary["n_oasis_subjects_indexed"] == 4
    assert summary["n_linked"] == 3
    assert summary["n_label_checkable"] == 3 and summary["n_label_agree"] == 2
    assert summary["min_pixel_correlation_linked"] > 0.95  # fixture images are JPEG-encoded twice

    out = pd.read_csv(processed / "oasis_crosslink.csv").set_index("image_uid")
    assert out.loc["u2", "linked_subject_id"] == "OAS1_0003"
    assert not out.loc["u3", "label_agrees"]
    assert json.loads((processed / "oasis_crosslink_summary.json").read_text())["n_linked"] == 3


def test_cdr_by_subject_uses_first_session():
    clinical = pd.DataFrame({"ID": ["OAS1_0001_MR2", "OAS1_0001_MR1", "OAS1_0002_MR1"], "CDR": [0.5, 0.5, np.nan]})
    cdr = cdr_by_subject(clinical)
    assert cdr["OAS1_0001"] == 0.5 and np.isnan(cdr["OAS1_0002"])


def test_pixel_correlation_handles_resized_images(volumes):
    vol = volumes["OAS1_0003"]
    small = _kaggle_like(vol, 15).resize((32, 32))
    assert pixel_correlation(small, vol[:, :, 15]) > 0.95
    assert pixel_correlation(small, volumes["OAS1_0001"][:, :, 15]) < 0.5


def _fake_repo_with_oasis(tmp_path, volumes):
    root = tmp_path / "repo"
    (root / "configs" / "data").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname='fake'\n")
    (root / "configs/data/kaggle_alzheimer_4class.yaml").write_text(
        "dataset_name: kaggle_alzheimer_4class\nraw_dir: data/raw/kaggle\nprocessed_dir: data/processed/kaggle\n"
        "class_labels: [NonDemented, VeryMildDemented, MildDemented, ModerateDemented]\n"
    )
    (root / "configs/data/oasis1.yaml").write_text(
        "dataset_name: oasis1\nraw_dir: data/raw/oasis1\nprocessed_dir: data/processed/oasis1\n"
        "clinical_xlsx_name: oasis_cross-sectional.xlsx\n"
    )
    oasis_raw = root / "data/raw/oasis1"
    for sid, vol in volumes.items():
        _write_analyze(oasis_raw / f"{sid}_MR1/PROCESSED/MPRAGE/T88_111/{sid}_MR1_mpr_n4_anon_111_t88_masked_gfc.img", vol)
    pd.DataFrame({"ID": [f"{s}_MR1" for s in volumes], "CDR": [0.0, 0.5, 1.0, np.nan]}).to_excel(
        oasis_raw / "oasis_cross-sectional.xlsx", index=False
    )
    return root


def test_folder_mode_audits_a_resized_mirror_with_duplicated_test(tmp_path, volumes):
    import shutil

    from leakaudit.identity.build_oasis_crosslink import run_folder

    root = _fake_repo_with_oasis(tmp_path, volumes)
    mirror = tmp_path / "mirror" / "Some Dataset"
    plan = [("train", "NonDemented", "OAS1_0001", 12), ("train", "VeryMildDemented", "OAS1_0002", 14),
            ("train", "MildDemented", "OAS1_0003", 16), ("test", "NonDemented", "OAS1_0001", 20)]
    for i, (split, cls, sid, z) in enumerate(plan):
        d = mirror / split / cls
        d.mkdir(parents=True, exist_ok=True)
        # PNG, not JPEG: a 40x40 image JPEG-encoded twice drifts past the link
        # threshold, a fixture artifact (real 128x128 mirror images stay <= 11).
        _kaggle_like(volumes[sid], z).resize((40, 40)).save(d / f"img{i}.png")
    # one test image that is a byte-for-byte copy of a train image
    (mirror / "test/MildDemented").mkdir(parents=True)
    shutil.copy(mirror / "train/MildDemented/img2.png", mirror / "test/MildDemented/copy.png")

    summary = run_folder(root, mirror, tmp_path / "out", max_phash_distance=12, min_margin=10)
    assert summary["n_linked"] == 5 and summary["n_label_agree"] == 5
    assert summary["image_sizes"] == {"40x40": 5}
    assert summary["shipped_split_present"] is True
    assert summary["n_train_images"] == 3 and summary["n_test_images"] == 2
    assert summary["n_subjects_in_both"] == 2  # OAS1_0001 (different slice) and OAS1_0003 (exact copy)
    assert summary["n_test_images_with_subject_in_train"] == 2
    assert summary["n_test_images_byte_identical_to_a_train_image"] == 1

    out = pd.read_csv(tmp_path / "out" / "oasis_crosslink.csv").set_index("image_uid")
    assert out.loc["test/MildDemented/copy.png", "linked_subject_id"] == "OAS1_0003"
    assert out.loc["train/VeryMildDemented/img1.png", "split"] == "train"


def test_folder_mode_without_split_folders_reports_no_split(tmp_path, volumes):
    from leakaudit.identity.build_oasis_crosslink import run_folder

    root = _fake_repo_with_oasis(tmp_path, volumes)
    flat = tmp_path / "flat" / "NonDemented"
    flat.mkdir(parents=True)
    _kaggle_like(volumes["OAS1_0001"], 12).save(flat / "a.jpg")
    summary = run_folder(root, flat.parent, tmp_path / "out2", 12, 10)
    assert summary["shipped_split_present"] is False and summary["n_linked"] == 1
    with pytest.raises(FileNotFoundError, match="no images"):
        run_folder(root, tmp_path / "empty_does_not_exist", tmp_path / "o3", 12, 10)
