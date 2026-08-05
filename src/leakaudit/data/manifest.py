"""Renders a `data/MANIFEST.md`-shaped draft from what M0 can actually derive.

Some template fields (Source URL, Retrieved on, License, Fetch command) are not
recoverable from the files on disk and are left as explicit TODOs for a human
to fill in — this module never writes into `data/MANIFEST.md` itself, since
that file is human-owned per `data/README.md`; a draft is printed for review
and pasted in by hand, the same way a decision record is.
"""

from __future__ import annotations

from leakaudit.data.validate import ValidationReport

_TEMPLATE = """\
## {dataset_name}

- **Source URL:** TODO — not derivable from `data/raw/`
- **Retrieved on:** TODO — not derivable from `data/raw/` (earliest raw file mtime: {earliest_mtime})
- **License / terms of use:** TODO — not derivable from `data/raw/`
- **Size / n rows / n subjects:** {size_summary}
- **Checksum (sha256):** {dataset_digest}
- **Grouping key:** {grouping_key}
- **Temporal key:** {temporal_key}
- **Known issues:** {known_issues}
- **Fetch command:** TODO — not derivable from `data/raw/`
"""


def _format_known_issues(report: ValidationReport) -> str:
    non_pass = [c for c in report.checks if c.status != "pass"]
    if not non_pass:
        return "none found by M0 validation"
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
