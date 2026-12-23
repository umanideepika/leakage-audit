from leakaudit.data.manifest import render_manifest_entry
from leakaudit.data.validate import ValidationReport


def test_render_manifest_entry_includes_all_template_fields():
    report = ValidationReport(dataset_name="example")
    report.add("some_check", "pass", "looked fine")

    entry = render_manifest_entry(
        dataset_name="example",
        dataset_digest="deadbeef",
        size_summary="10 images",
        grouping_key="none",
        temporal_key="none",
        report=report,
        earliest_mtime="2024-01-01T00:00:00",
    )

    for label in (
        "Source URL",
        "Retrieved on",
        "License / terms of use",
        "Size / n rows / n subjects",
        "Checksum (sha256)",
        "Grouping key",
        "Temporal key",
        "Known issues",
        "Fetch command",
    ):
        assert f"**{label}:**" in entry

    assert "deadbeef" in entry
    assert "10 images" in entry
    assert "none found by data validation" in entry


def test_render_manifest_entry_surfaces_non_passing_checks_as_known_issues():
    report = ValidationReport(dataset_name="example")
    report.add("acquisition_completeness", "warn", "3 of 39 sessions have fewer acquisitions")
    report.add("decodability", "fail", "1 undecodable file")

    entry = render_manifest_entry(
        dataset_name="example",
        dataset_digest="deadbeef",
        size_summary="10 images",
        grouping_key="none",
        temporal_key="none",
        report=report,
        earliest_mtime="2024-01-01T00:00:00",
    )

    assert "[warn] acquisition_completeness" in entry
    assert "[fail] decodability" in entry
    assert "none found by data validation" not in entry
