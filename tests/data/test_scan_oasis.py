import pandas as pd
import pytest

from leakaudit.data.schema import OASIS_CLINICAL_COLUMNS
from leakaudit.data.scan_oasis import OasisScanConfig, scan_oasis

XLSX_NAME = "oasis_cross-sectional.xlsx"


def _write_clinical_xlsx(raw_dir, rows):
    df = pd.DataFrame(rows, columns=OASIS_CLINICAL_COLUMNS)
    df.to_excel(raw_dir / XLSX_NAME, index=False, engine="openpyxl")


def _write_acquisition(session_dir, scan_number, with_hdr=True):
    raw_subdir = session_dir / "RAW"
    raw_subdir.mkdir(parents=True, exist_ok=True)
    stem = f"{session_dir.name}_mpr-{scan_number}_anon"
    (raw_subdir / f"{stem}.img").write_bytes(f"volume-{scan_number}".encode())
    if with_hdr:
        (raw_subdir / f"{stem}.hdr").write_bytes(b"header")


def _make_corpus(raw_dir):
    raw_dir.mkdir(parents=True, exist_ok=True)

    # OAS1_0001_MR1: full 4 acquisitions, has a clinical row, second session too
    for n in range(1, 5):
        _write_acquisition(raw_dir / "OAS1_0001_MR1", n)

    # OAS1_0002_MR1: only 3 acquisitions (a real, expected condition in this cohort)
    for n in range(1, 4):
        _write_acquisition(raw_dir / "OAS1_0002_MR1", n)

    (raw_dir / ".DS_Store").touch()

    _write_clinical_xlsx(
        raw_dir,
        rows=[
            ["OAS1_0001_MR1", "F", "R", 74, 2, 3, 29, 0, 1344, 0.743, 1.306, "N/A"],
            ["OAS1_0001_MR2", "F", "R", 76, 2, 3, 28, 0, 1350, 0.740, 1.300, 730],
            ["OAS1_0002_MR1", "M", "R", 55, 4, 1, 29, 0, 1147, 0.81, 1.531, "N/A"],
            ["OAS1_0003_MR1", "F", "L", 61, 3, 2, 30, 0, 1200, 0.77, 1.4, "N/A"],  # no imaging dir
        ],
    )
    return raw_dir


def test_scan_oasis_splits_subject_and_session_correctly(tmp_path):
    raw_dir = _make_corpus(tmp_path / "raw")
    config = OasisScanConfig("oasis_test", raw_dir, XLSX_NAME)

    imaging, clinical = scan_oasis(config)

    subj_1 = imaging.loc[imaging["session_id"] == "OAS1_0001_MR1", "subject_id"].unique()
    assert list(subj_1) == ["OAS1_0001"]

    row_mr2 = clinical.loc[clinical["ID"] == "OAS1_0001_MR2"].iloc[0]
    assert row_mr2["subject_id"] == "OAS1_0001"
    row_mr1 = clinical.loc[clinical["ID"] == "OAS1_0001_MR1"].iloc[0]
    assert row_mr1["subject_id"] == "OAS1_0001"
    assert row_mr1["subject_id"] == row_mr2["subject_id"]
    assert row_mr1["session_uid"] != row_mr2["session_uid"]  # same subject, different session identity


def test_scan_oasis_records_acquisition_count_per_session(tmp_path):
    raw_dir = _make_corpus(tmp_path / "raw")
    config = OasisScanConfig("oasis_test", raw_dir, XLSX_NAME)

    imaging, _ = scan_oasis(config)

    counts = imaging.groupby("session_id")["scan_number"].nunique().to_dict()
    assert counts == {"OAS1_0001_MR1": 4, "OAS1_0002_MR1": 3}


def test_scan_oasis_cross_references_imaging_and_clinical(tmp_path):
    raw_dir = _make_corpus(tmp_path / "raw")
    config = OasisScanConfig("oasis_test", raw_dir, XLSX_NAME)

    imaging, clinical = scan_oasis(config)

    assert imaging["has_clinical_row"].all()
    has_imaging_flags = dict(zip(clinical["ID"], clinical["has_imaging"]))
    assert has_imaging_flags["OAS1_0001_MR1"] is True
    assert has_imaging_flags["OAS1_0003_MR1"] is False  # clinical row, no imaging dir


def test_scan_oasis_flags_missing_hdr_as_none(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _write_acquisition(raw_dir / "OAS1_0001_MR1", 1, with_hdr=False)
    _write_clinical_xlsx(raw_dir, rows=[["OAS1_0001_MR1", "F", "R", 74, 2, 3, 29, 0, 1344, 0.743, 1.306, "N/A"]])
    config = OasisScanConfig("oasis_test", raw_dir, XLSX_NAME)

    imaging, _ = scan_oasis(config)

    assert imaging.iloc[0]["hdr_relative_path"] is None


def test_scan_oasis_raises_on_unexpected_subject_folder_name(tmp_path):
    raw_dir = tmp_path / "raw"
    (raw_dir / "not_a_subject_folder").mkdir(parents=True)
    _write_clinical_xlsx(raw_dir, rows=[])
    config = OasisScanConfig("oasis_test", raw_dir, XLSX_NAME)

    with pytest.raises(ValueError):
        scan_oasis(config)


def test_scan_oasis_raises_on_clinical_schema_drift(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    bad_df = pd.DataFrame([{"ID": "OAS1_0001_MR1", "UnexpectedColumn": 1}])
    bad_df.to_excel(raw_dir / XLSX_NAME, index=False, engine="openpyxl")
    config = OasisScanConfig("oasis_test", raw_dir, XLSX_NAME)

    with pytest.raises(ValueError):
        scan_oasis(config)


def test_scan_oasis_full_rerun_is_byte_identical(tmp_path):
    raw_dir = _make_corpus(tmp_path / "raw")
    config = OasisScanConfig("oasis_test", raw_dir, XLSX_NAME)

    imaging_1, clinical_1 = scan_oasis(config)
    imaging_2, clinical_2 = scan_oasis(config)

    assert imaging_1.equals(imaging_2)
    assert clinical_1.equals(clinical_2)
