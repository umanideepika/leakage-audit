import struct

import numpy as np
import pandas as pd
import pytest

from leakaudit.reproductions.yagis2021.slice_dataset import build_slice_dataset, restrict_reference_set_by_subject
from leakaudit.reproductions.yagis2021.slice_extraction import SLICE_RANGE


def _write_subject_volume(raw_dir, subject_id, depth=SLICE_RANGE[1], seed=0):
    session_dir = raw_dir / f"{subject_id}_MR1" / "RAW"
    session_dir.mkdir(parents=True)
    stem = f"{subject_id}_MR1_mpr-1_anon"

    rng = np.random.default_rng(seed)
    nx, ny, nz = 8, 8, depth
    data = rng.integers(0, 4096, size=(nx, ny, nz), dtype=np.int16).astype(">i2")

    hdr = bytearray(348)
    struct.pack_into(">i", hdr, 0, 348)
    struct.pack_into(">8h", hdr, 40, 4, nx, ny, nz, 1, 0, 0, 0)
    struct.pack_into(">h", hdr, 70, 4)
    struct.pack_into(">h", hdr, 72, 16)
    struct.pack_into(">8f", hdr, 76, 0.0, 1.0, 1.0, 1.25, 0.0, 0.0, 0.0, 0.0)

    (session_dir / f"{stem}.hdr").write_bytes(bytes(hdr))
    (session_dir / f"{stem}.img").write_bytes(data.tobytes(order="F"))


def _clinical_table(subject_ids, cdr_values, has_imaging=True):
    rows = []
    for sid, cdr in zip(subject_ids, cdr_values):
        rows.append({"subject_id": sid, "CDR": cdr, "has_imaging": has_imaging})
    return pd.DataFrame(rows)


def test_build_slice_dataset_produces_one_group_per_subject(tmp_path):
    raw_dir = tmp_path / "raw"
    interim_dir = tmp_path / "interim"
    for sid in ["OAS1_0001", "OAS1_0002"]:
        _write_subject_volume(raw_dir, sid)
    clinical = _clinical_table(["OAS1_0001", "OAS1_0002"], [0.0, 1.0])

    registry, feature_table, skipped = build_slice_dataset(clinical, raw_dir, interim_dir)

    assert skipped == ()
    assert set(registry["group_type"]) == {"subject"}
    assert set(registry["group_id"]) == {"OAS1_0001", "OAS1_0002"}
    assert registry.groupby("group_id").size().nunique() == 1  # every subject contributes the same slice count
    assert len(feature_table) == len(registry)
    assert feature_table["image_uid"].is_unique


def test_build_slice_dataset_binarizes_label_as_cdr_greater_than_zero(tmp_path):
    raw_dir = tmp_path / "raw"
    interim_dir = tmp_path / "interim"
    for sid in ["OAS1_0001", "OAS1_0002"]:
        _write_subject_volume(raw_dir, sid)
    clinical = _clinical_table(["OAS1_0001", "OAS1_0002"], [0.0, 1.0])

    _, feature_table, _ = build_slice_dataset(clinical, raw_dir, interim_dir)

    labels = feature_table.drop_duplicates("subject_id").set_index("subject_id")["demented"]
    assert labels["OAS1_0001"] == 0
    assert labels["OAS1_0002"] == 1


def test_build_slice_dataset_reports_subjects_missing_the_raw_acquisition(tmp_path):
    raw_dir = tmp_path / "raw"
    interim_dir = tmp_path / "interim"
    _write_subject_volume(raw_dir, "OAS1_0001")
    # OAS1_0002 has a clinical row but no raw acquisition on disk
    clinical = _clinical_table(["OAS1_0001", "OAS1_0002"], [0.0, 1.0])

    registry, feature_table, skipped = build_slice_dataset(clinical, raw_dir, interim_dir)

    assert skipped == ("OAS1_0002",)
    assert set(registry["group_id"]) == {"OAS1_0001"}


def test_build_slice_dataset_excludes_subjects_without_a_usable_label(tmp_path):
    raw_dir = tmp_path / "raw"
    interim_dir = tmp_path / "interim"
    _write_subject_volume(raw_dir, "OAS1_0001")
    _write_subject_volume(raw_dir, "OAS1_0002")
    clinical = _clinical_table(["OAS1_0001", "OAS1_0002"], [0.0, np.nan])

    registry, _, _ = build_slice_dataset(clinical, raw_dir, interim_dir)

    assert set(registry["group_id"]) == {"OAS1_0001"}


def test_restrict_reference_set_by_subject_joins_on_subject_id(tmp_path):
    raw_dir = tmp_path / "raw"
    interim_dir = tmp_path / "interim"
    for sid in ["OAS1_0001", "OAS1_0002"]:
        _write_subject_volume(raw_dir, sid)
    clinical = _clinical_table(["OAS1_0001", "OAS1_0002"], [0.0, 1.0])
    registry, _, _ = build_slice_dataset(clinical, raw_dir, interim_dir)

    d_ref_partition = pd.DataFrame(
        {
            "image_uid": ["irrelevant-volume-uid-1", "irrelevant-volume-uid-2"],
            "subject_id": ["OAS1_0001", "OAS1_0002"],
            "partition": ["d_ref", "working_set"],
        }
    )

    fold = restrict_reference_set_by_subject(d_ref_partition, registry)

    subject_by_uid = registry.set_index("image_uid")["group_id"]
    assert (fold.loc[subject_by_uid == "OAS1_0001"] == "d_ref").all()
    assert (fold.loc[subject_by_uid == "OAS1_0002"] == "working_set").all()


def test_restrict_reference_set_by_subject_raises_on_a_subject_missing_from_the_partition(tmp_path):
    raw_dir = tmp_path / "raw"
    interim_dir = tmp_path / "interim"
    _write_subject_volume(raw_dir, "OAS1_0001")
    clinical = _clinical_table(["OAS1_0001"], [0.0])
    registry, _, _ = build_slice_dataset(clinical, raw_dir, interim_dir)

    d_ref_partition = pd.DataFrame(
        {"image_uid": ["other-uid"], "subject_id": ["OAS1_9999"], "partition": ["d_ref"]}
    )

    with pytest.raises(ValueError, match="not present in the committed D_ref partition"):
        restrict_reference_set_by_subject(d_ref_partition, registry)
