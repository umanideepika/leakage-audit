import pytest
from PIL import Image

from leakaudit.data.scan_kaggle import KaggleScanConfig, scan_kaggle

CLASS_LABELS = ("NonDemented", "MildDemented")


def _make_corpus(raw_dir):
    for label in CLASS_LABELS:
        (raw_dir / label).mkdir(parents=True)

    files = {
        "NonDemented": {
            "0007d7c8-609f-4339-b810-727535907c42.jpg": (10, 20, 30),  # uuid
            "nonDem12.jpg": (40, 50, 60),  # named
            "aug_1_nonDem12.jpg": (40, 50, 60),  # augmented_resolvable, exact dup of nonDem12
            "26.jpg": (15, 25, 35),  # indexed_export, bare
            "26 (2).jpg": (16, 26, 36),  # indexed_export, collision-suffixed
            "aug_3_26 (2).jpg": (16, 26, 36),  # augmented_resolvable via indexed_export source
        },
        "MildDemented": {
            "aug_2_00a8b416-a0cf-4aa5-bad2-97086a8da059.jpg": (70, 80, 90),  # augmented_unresolvable
            "totally_unexpected_name.jpg": (100, 110, 120),  # unrecognized
        },
    }
    for label, entries in files.items():
        for filename, color in entries.items():
            Image.new("RGB", (16, 16), color=color).save(raw_dir / label / filename)

    # OS cruft that must be ignored, not scanned
    (raw_dir / ".DS_Store").touch()

    return raw_dir


def test_scan_kaggle_classifies_filenames_correctly(tmp_path):
    raw_dir = _make_corpus(tmp_path / "raw")
    config = KaggleScanConfig("kaggle_test", raw_dir, CLASS_LABELS)

    inventory = scan_kaggle(config)

    kinds = dict(zip(inventory["relative_path"], inventory["filename_kind"]))
    assert kinds["NonDemented/0007d7c8-609f-4339-b810-727535907c42.jpg"] == "uuid"
    assert kinds["NonDemented/nonDem12.jpg"] == "named"
    assert kinds["NonDemented/aug_1_nonDem12.jpg"] == "augmented_resolvable"
    assert kinds["NonDemented/26.jpg"] == "indexed_export"
    assert kinds["NonDemented/26 (2).jpg"] == "indexed_export"
    assert kinds["NonDemented/aug_3_26 (2).jpg"] == "augmented_resolvable"
    assert kinds["MildDemented/aug_2_00a8b416-a0cf-4aa5-bad2-97086a8da059.jpg"] == "augmented_unresolvable"
    assert kinds["MildDemented/totally_unexpected_name.jpg"] == "unrecognized"


def test_scan_kaggle_records_stable_deterministic_uids(tmp_path):
    raw_dir = _make_corpus(tmp_path / "raw")
    config = KaggleScanConfig("kaggle_test", raw_dir, CLASS_LABELS)

    first = scan_kaggle(config)
    second = scan_kaggle(config)

    assert list(first["image_uid"]) == list(second["image_uid"])
    assert first["image_uid"].nunique() == len(first)


def test_scan_kaggle_computes_a_single_dataset_digest(tmp_path):
    raw_dir = _make_corpus(tmp_path / "raw")
    config = KaggleScanConfig("kaggle_test", raw_dir, CLASS_LABELS)

    inventory = scan_kaggle(config)

    assert inventory["dataset_digest"].nunique() == 1


def test_scan_kaggle_full_rerun_is_byte_identical(tmp_path):
    raw_dir = _make_corpus(tmp_path / "raw")
    config = KaggleScanConfig("kaggle_test", raw_dir, CLASS_LABELS)

    first = scan_kaggle(config).sort_values("relative_path").reset_index(drop=True)
    second = scan_kaggle(config).sort_values("relative_path").reset_index(drop=True)

    assert first.equals(second)


def test_scan_kaggle_raises_on_missing_class_folder(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "NonDemented").mkdir()
    # MildDemented folder deliberately absent

    config = KaggleScanConfig("kaggle_test", raw_dir, CLASS_LABELS)

    with pytest.raises(FileNotFoundError):
        scan_kaggle(config)


def test_scan_kaggle_raises_on_unexpected_non_jpg_file(tmp_path):
    raw_dir = tmp_path / "raw"
    for label in CLASS_LABELS:
        (raw_dir / label).mkdir(parents=True)
    (raw_dir / "NonDemented" / "notes.txt").write_text("stray file")

    config = KaggleScanConfig("kaggle_test", raw_dir, CLASS_LABELS)

    with pytest.raises(ValueError):
        scan_kaggle(config)


def test_scan_kaggle_marks_corrupt_file_undecodable_without_crashing(tmp_path):
    raw_dir = tmp_path / "raw"
    for label in CLASS_LABELS:
        (raw_dir / label).mkdir(parents=True)
    Image.new("RGB", (16, 16), color=(1, 2, 3)).save(raw_dir / "NonDemented" / "nonDem1.jpg")
    (raw_dir / "MildDemented" / "mildDem1.jpg").write_bytes(b"not actually a jpeg")

    config = KaggleScanConfig("kaggle_test", raw_dir, CLASS_LABELS)

    inventory = scan_kaggle(config)

    row = inventory.loc[inventory["relative_path"] == "MildDemented/mildDem1.jpg"].iloc[0]
    assert row["decodable"] == False  # noqa: E712 (numpy bool, not Python bool)
    assert row["dhash256"] is None
    other = inventory.loc[inventory["relative_path"] == "NonDemented/nonDem1.jpg"].iloc[0]
    assert other["decodable"] == True  # noqa: E712
