import numpy as np
import pytest
from PIL import Image

from leakaudit.reproductions.yagis2021.analyze_format import AnalyzeVolume
from leakaudit.reproductions.yagis2021.slice_extraction import (
    N_SLICES,
    SLICE_RANGE,
    extract_and_write_slices,
    slice_indices,
)


def test_slice_indices_are_within_range_and_unique():
    indices = slice_indices(depth=SLICE_RANGE[1] + 10)

    assert len(indices) == len(set(indices))
    assert all(SLICE_RANGE[0] <= i < SLICE_RANGE[1] for i in indices)
    assert len(indices) <= N_SLICES


def test_slice_indices_raises_when_range_exceeds_volume_depth():
    with pytest.raises(ValueError, match="exceeds volume depth"):
        slice_indices(depth=SLICE_RANGE[1] - 1)


def test_extract_and_write_slices_writes_one_readable_png_per_index(tmp_path):
    rng = np.random.default_rng(0)
    data = rng.integers(0, 4096, size=(16, 16, SLICE_RANGE[1]), dtype=np.int32)
    volume = AnalyzeVolume(data=data, voxel_dims=(1.0, 1.0, 1.25))

    rows = extract_and_write_slices(volume, tmp_path, stem="subj")

    assert len(rows) == len(slice_indices(SLICE_RANGE[1]))
    for row in rows:
        assert row["path"].is_file()
        with Image.open(row["path"]) as im:
            assert im.mode == "L"
            assert im.size == (16, 16)


def test_normalized_slices_span_close_to_the_full_uint8_range(tmp_path):
    # a slice with real intensity variation should not collapse to a near-
    # constant image after normalization -- that would signal a broken
    # percentile-clip/scale step, not just "low contrast" source data.
    data = np.zeros((32, 32, SLICE_RANGE[1]), dtype=np.int32)
    data[8:24, 8:24, :] = 4000  # a bright square on a dark background, every slice
    volume = AnalyzeVolume(data=data, voxel_dims=(1.0, 1.0, 1.25))

    rows = extract_and_write_slices(volume, tmp_path, stem="subj")

    with Image.open(rows[0]["path"]) as im:
        arr = np.asarray(im)
    assert arr.min() < 10
    assert arr.max() > 245


def test_is_idempotent_overwriting_rather_than_accumulating(tmp_path):
    data = np.zeros((8, 8, SLICE_RANGE[1]), dtype=np.int32)
    volume = AnalyzeVolume(data=data, voxel_dims=(1.0, 1.0, 1.25))

    extract_and_write_slices(volume, tmp_path, stem="subj")
    extract_and_write_slices(volume, tmp_path, stem="subj")

    written_files = list(tmp_path.glob("subj_slice*.png"))
    assert len(written_files) == len(slice_indices(SLICE_RANGE[1]))


def test_slice_indices_accepts_custom_range_and_count():
    assert slice_indices(depth=128, slice_range=(16, 112), n_slices=4) == [16, 48, 79, 111]
    assert slice_indices(depth=128) == slice_indices()  # defaults unchanged
