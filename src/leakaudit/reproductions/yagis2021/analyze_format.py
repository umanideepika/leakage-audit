"""Minimal reader for the Analyze 7.5 format (paired `.hdr` + `.img` files)
that OASIS-1's raw MPRAGE acquisitions ship in. No dependency already in this
project (numpy/pandas/pillow/pyyaml/openpyxl/imagehash/scipy/scikit-learn)
reads this format, and pulling in a full neuroimaging library (nibabel) for
one reproduction's slice extraction was judged disproportionate: the format
is a short, fixed 348-byte header followed by a raw binary voxel array,
fully within reach of the standard library's `struct` plus `numpy`.

Verified empirically against this repository's actual files (see
`tests/reproductions/yagis2021/test_analyze_format.py` and the reproduction's
README): OASIS-1's raw acquisitions are big-endian, `sizeof_hdr=348`,
`datatype=4` (DT_SIGNED_SHORT / int16), dims (256, 256, 128).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_HEADER_SIZE = 348
_DIM_OFFSET = 40
_DATATYPE_OFFSET = 70
_PIXDIM_OFFSET = 76

# Analyze 7.5 datatype codes -> numpy dtype, decoded big-endian throughout.
_DTYPE_BY_CODE = {
    2: np.dtype(">u1"),  # DT_UNSIGNED_CHAR
    4: np.dtype(">i2"),  # DT_SIGNED_SHORT
    8: np.dtype(">i4"),  # DT_SIGNED_INT
    16: np.dtype(">f4"),  # DT_FLOAT
    64: np.dtype(">f8"),  # DT_DOUBLE
}


@dataclass(frozen=True)
class AnalyzeVolume:
    data: np.ndarray  # shape (nx, ny, nz); x fastest-varying in the file, per format spec
    voxel_dims: tuple  # (dx, dy, dz) in mm, from the header's pixdim


def _read_header(hdr_path: Path) -> dict:
    raw = hdr_path.read_bytes()
    if len(raw) < _HEADER_SIZE:
        raise ValueError(f"{hdr_path}: header shorter than the required {_HEADER_SIZE} bytes")

    sizeof_hdr = struct.unpack(">i", raw[0:4])[0]
    if sizeof_hdr != _HEADER_SIZE:
        raise ValueError(
            f"{hdr_path}: not a big-endian Analyze 7.5 header (sizeof_hdr={sizeof_hdr}, expected {_HEADER_SIZE})"
        )

    dim = struct.unpack(">8h", raw[_DIM_OFFSET : _DIM_OFFSET + 16])
    datatype = struct.unpack(">h", raw[_DATATYPE_OFFSET : _DATATYPE_OFFSET + 2])[0]
    pixdim = struct.unpack(">8f", raw[_PIXDIM_OFFSET : _PIXDIM_OFFSET + 32])
    return {"dim": dim, "datatype": datatype, "pixdim": pixdim}


def load_analyze_volume(img_path: Path) -> AnalyzeVolume:
    hdr_path = img_path.with_suffix(".hdr")
    if not hdr_path.is_file():
        raise FileNotFoundError(f"no matching header for {img_path}: expected {hdr_path}")

    header = _read_header(hdr_path)
    if header["datatype"] not in _DTYPE_BY_CODE:
        raise ValueError(f"{img_path}: unsupported Analyze datatype code {header['datatype']}")

    nx, ny, nz = header["dim"][1], header["dim"][2], header["dim"][3]
    dtype = _DTYPE_BY_CODE[header["datatype"]]

    flat = np.fromfile(img_path, dtype=dtype)
    expected = nx * ny * nz
    if flat.size != expected:
        raise ValueError(f"{img_path}: expected {expected} voxels ({nx}x{ny}x{nz}), read {flat.size}")

    # Analyze 7.5 stores voxels with x fastest-varying, then y, then z --
    # equivalent to Fortran-order reshape onto (nx, ny, nz).
    volume = flat.reshape((nx, ny, nz), order="F")
    voxel_dims = (float(header["pixdim"][1]), float(header["pixdim"][2]), float(header["pixdim"][3]))
    return AnalyzeVolume(data=volume, voxel_dims=voxel_dims)
