import struct

import numpy as np
import pytest

from leakaudit.reproductions.yagis2021.analyze_format import load_analyze_volume


def _write_analyze_pair(tmp_path, stem, dim, datatype, pixdim, data: np.ndarray):
    hdr = bytearray(348)
    struct.pack_into(">i", hdr, 0, 348)
    dim8 = (4, dim[0], dim[1], dim[2], 1, 0, 0, 0)
    struct.pack_into(">8h", hdr, 40, *dim8)
    struct.pack_into(">h", hdr, 70, datatype)
    bitpix = {2: 8, 4: 16, 8: 32, 16: 32, 64: 64}.get(datatype, 8)
    struct.pack_into(">h", hdr, 72, bitpix)
    pixdim8 = (0.0, pixdim[0], pixdim[1], pixdim[2], 0.0, 0.0, 0.0, 0.0)
    struct.pack_into(">8f", hdr, 76, *pixdim8)

    hdr_path = tmp_path / f"{stem}.hdr"
    img_path = tmp_path / f"{stem}.img"
    hdr_path.write_bytes(bytes(hdr))
    img_path.write_bytes(data.tobytes(order="F"))
    return img_path


def test_round_trips_a_small_int16_volume(tmp_path):
    data = np.arange(2 * 3 * 4, dtype=">i2").reshape((2, 3, 4), order="F")
    img_path = _write_analyze_pair(tmp_path, "vol", dim=(2, 3, 4), datatype=4, pixdim=(1.0, 1.0, 1.25), data=data)

    volume = load_analyze_volume(img_path)

    assert volume.data.shape == (2, 3, 4)
    assert volume.voxel_dims == (1.0, 1.0, 1.25)
    np.testing.assert_array_equal(volume.data, data)


def test_raises_on_missing_header(tmp_path):
    img_path = tmp_path / "orphan.img"
    img_path.write_bytes(b"\x00" * 16)

    with pytest.raises(FileNotFoundError, match="no matching header"):
        load_analyze_volume(img_path)


def test_raises_on_wrong_endianness_or_corrupt_header(tmp_path):
    hdr_path = tmp_path / "bad.hdr"
    img_path = tmp_path / "bad.img"
    hdr_path.write_bytes(b"\x00" * 348)  # sizeof_hdr reads as 0, not 348
    img_path.write_bytes(b"\x00" * 16)

    with pytest.raises(ValueError, match="not a big-endian Analyze 7.5 header"):
        load_analyze_volume(img_path)


def test_raises_on_unsupported_datatype(tmp_path):
    data = np.zeros((2, 2, 2), dtype=">u1")
    img_path = _write_analyze_pair(tmp_path, "vol", dim=(2, 2, 2), datatype=128, pixdim=(1.0, 1.0, 1.0), data=data)

    with pytest.raises(ValueError, match="unsupported Analyze datatype"):
        load_analyze_volume(img_path)


def test_raises_when_file_size_does_not_match_declared_dims(tmp_path):
    hdr_path = tmp_path / "short.hdr"
    img_path = tmp_path / "short.img"
    hdr = bytearray(348)
    struct.pack_into(">i", hdr, 0, 348)
    struct.pack_into(">8h", hdr, 40, 4, 10, 10, 10, 1, 0, 0, 0)
    struct.pack_into(">h", hdr, 70, 4)
    struct.pack_into(">h", hdr, 72, 16)
    hdr_path.write_bytes(bytes(hdr))
    img_path.write_bytes(np.zeros(5, dtype=">i2").tobytes())  # far fewer than 10*10*10 voxels

    with pytest.raises(ValueError, match="expected 1000 voxels"):
        load_analyze_volume(img_path)
