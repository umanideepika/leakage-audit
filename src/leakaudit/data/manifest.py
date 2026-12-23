"""Render a draft `data/MANIFEST.md` entry from what can be derived on disk.

Fields that cannot be recovered from the files (source URL, retrieval date,
license, fetch command) are left as TODOs. The draft is printed for review;
`data/MANIFEST.md` is edited by hand.
"""

from __future__ import annotations

from leakaudit.data.validate import ValidationReport

_TEMPLATE = """\
## {dataset_name}

- **Source URL:** TODO: not derivable from `data/raw/`
- **Retrieved on:** TODO: not derivable from `data/raw/` (earliest raw file mtime: {earliest_mtime})
- **License / terms of use:** TODO: not derivable from `data/raw/`
- **Size / n rows / n subjects:** {size_summary}
- **Checksum (sha256):** {dataset_digest}
- **Grouping key:** {grouping_key}
- **Temporal key:** {temporal_key}
- **Known issues:** {known_issues}
- **Fetch command:** TODO: not derivable from `data/raw/`
"""


def _format_known_issues(report: ValidationReport) -> str:
    non_pass = [c for c in report.checks if c.status != "pass"]
    if not non_pass:
        return "none found by data validation"
    return "; ".join(f"[{c.status}] {c.name}: {c.detail}" for c in non_pass)


def render_manifest_entry(
    dataset_name: str,
    dataset_digest: str,
    size_summary: str,
    grouping_key: str,
    temporal_key: str,
    report: ValidationReport,
    earliest_mtime: str,
) -> str:
    return _TEMPLATE.format(
        dataset_name=dataset_name,
        earliest_mtime=earliest_mtime,
        size_summary=size_summary,
        dataset_digest=dataset_digest,
        grouping_key=grouping_key,
        temporal_key=temporal_key,
        known_issues=_format_known_issues(report),
    )
