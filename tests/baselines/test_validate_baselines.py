import pandas as pd

from leakaudit.audits.structural import audit_structural_split
from leakaudit.baselines.exact_duplicate_only import audit_exact_duplicate_only
from leakaudit.baselines.trivial import audit_always_clean, audit_always_leaky
from leakaudit.baselines.validate_baselines import compare_detectors, compare_detectors_at_severities


def _registry(n_groups=30, group_size=4):
    rows = []
    for g in range(n_groups):
        for m in range(group_size):
            rows.append({"image_uid": f"g{g}_m{m}", "group_id": f"g{g}", "group_type": "subject"})
    return pd.DataFrame(rows)


def test_compare_detectors_produces_one_row_per_detector():
    registry = _registry()
    detectors = {
        "leakaudit": audit_structural_split,
        "always_clean": audit_always_clean,
        "always_leaky": audit_always_leaky,
    }

    result = compare_detectors("synthetic", "L3", registry, detectors, seeds=list(range(10)))

    assert len(result) == 3
    assert set(result["detector"]) == {"leakaudit", "always_clean", "always_leaky"}


def test_compare_detectors_gives_each_detector_identical_splits():
    # Every detector in one comparison must see the SAME seeded splits, not
    # independently-regenerated ones -- otherwise the comparison isn't
    # apples-to-apples. Verified by recording exactly which splits each
    # detector was called with and diffing them.
    registry = _registry(n_groups=10, group_size=4)
    seen_splits = {"leakaudit": [], "spy": []}

    def spy_detector(reg, split, leakage_type):
        seen_splits["spy"].append(split.sort_index())
        return audit_structural_split(reg, split, leakage_type)

    def leakaudit_recorder(reg, split, leakage_type):
        seen_splits["leakaudit"].append(split.sort_index())
        return audit_structural_split(reg, split, leakage_type)

    compare_detectors(
        "synthetic", "L3", registry,
        {"leakaudit": leakaudit_recorder, "spy": spy_detector},
        seeds=list(range(5)),
    )

    for a, b in zip(seen_splits["leakaudit"], seen_splits["spy"]):
        assert a.equals(b)


def test_compare_detectors_reports_correct_rates_matching_run_detector_validation():
    registry = _registry()

    result = compare_detectors(
        "synthetic", "L3", registry,
        {"always_clean": audit_always_clean, "always_leaky": audit_always_leaky},
        seeds=list(range(10)),
    )

    always_clean_row = result.loc[result["detector"] == "always_clean"].iloc[0]
    always_leaky_row = result.loc[result["detector"] == "always_leaky"].iloc[0]

    assert always_clean_row["detection_rate"] == 0.0
    assert always_clean_row["false_positive_rate"] == 0.0
    assert always_leaky_row["detection_rate"] == 1.0
    assert always_leaky_row["false_positive_rate"] == 1.0


def _content_duplicate_registry_with_exact_and_near_only_groups(n_near_only=38, n_exact=2, size=3):
    # Two disjoint kinds of eligible group: "near-only" groups have no
    # exact_cluster_id at all (the exact_duplicate_only baseline can never
    # see them), and "exact" groups do. This is what lets a severity sweep
    # separate the two detectors' real capability.
    rows = []
    for g in range(n_near_only):
        for m in range(size):
            rows.append(
                {
                    "image_uid": f"near{g}_m{m}",
                    "group_id": f"near{g}",
                    "group_type": "content_duplicate",
                    "exact_cluster_id": None,
                }
            )
    for g in range(n_exact):
        for m in range(size):
            rows.append(
                {
                    "image_uid": f"exact{g}_m{m}",
                    "group_id": f"exact{g}",
                    "group_type": "content_duplicate",
                    "exact_cluster_id": f"e{g}",
                }
            )
    return pd.DataFrame(rows)


def test_compare_detectors_at_severities_separates_detectors_that_tie_at_full_severity():
    registry = _content_duplicate_registry_with_exact_and_near_only_groups()
    detectors = {"leakaudit": audit_structural_split, "exact_only": audit_exact_duplicate_only}
    seeds = list(range(15))

    result = compare_detectors_at_severities(
        "synthetic", "L2", registry, detectors, severities=[0.025, 1.0], seeds=seeds
    )

    full = result.loc[result["severity"] == 1.0].set_index("detector")
    low = result.loc[result["severity"] == 0.025].set_index("detector")

    # At full severity every eligible group is violated, including the
    # exact-duplicate ones, so both detectors catch it every time.
    assert full.loc["leakaudit", "detection_rate"] == 1.0
    assert full.loc["exact_only", "detection_rate"] == 1.0

    # At low severity exactly one of the 40 eligible groups is violated per
    # trial, drawn uniformly -- only a 2/40 chance it's one of the two
    # exact-duplicate groups this baseline can see. The real detector
    # catches a near-only violation just as reliably as an exact one, so it
    # should still detect (almost) every trial while exact_only detects
    # only a small fraction of them.
    assert low.loc["exact_only", "detection_rate"] < low.loc["leakaudit", "detection_rate"]
