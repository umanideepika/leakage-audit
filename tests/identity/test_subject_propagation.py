import pandas as pd
import pytest

from leakaudit.identity.subject_propagation import class_consistency, propagate_subjects


def _clusters(mapping):
    return pd.DataFrame(list(mapping.items()), columns=["image_uid", "fuzzy_cluster_id"])


def _links(mapping):
    return pd.DataFrame(
        [(u, s is not None, s) for u, s in mapping.items()], columns=["image_uid", "linked", "linked_subject_id"]
    )


@pytest.fixture
def scenario():
    # c1: one linked original + two augmented copies           -> propagate S1
    # c2: two originals of the same subject + one copy          -> propagate S2, purity-testable, pure
    # c3: originals of two different subjects + one copy        -> conflict, copy stays unassigned
    # c4: copies only, no anchor                                -> unresolved
    # c5: an unlinked original as a singleton                   -> unresolved
    clusters = _clusters(
        {"o1": "c1", "a1": "c1", "a2": "c1",
         "o2": "c2", "o3": "c2", "a3": "c2",
         "o4": "c3", "o5": "c3", "a4": "c3",
         "a5": "c4", "a6": "c4",
         "o6": "c5"}
    )
    links = _links({"o1": "S1", "o2": "S2", "o3": "S2", "o4": "S3", "o5": "S4", "o6": None})
    return clusters, links


def test_propagation_outcomes(scenario):
    result = propagate_subjects(*scenario, mode="cluster")
    a = result.assignments.set_index("image_uid")
    assert a.loc[["a1", "a2"], "subject_id"].tolist() == ["S1", "S1"]
    assert (a.loc[["a1", "a2", "a3"], "subject_source"] == "propagated").all()
    assert a.loc["a3", "subject_id"] == "S2"
    assert a.loc["o1", "subject_source"] == "direct"
    # conflict: direct links survive, the copy gets nothing
    assert a.loc["o4", "subject_id"] == "S3" and a.loc["o5", "subject_id"] == "S4"
    assert a.loc["a4", "subject_source"] == "conflict" and pd.isna(a.loc["a4", "subject_id"])
    assert (a.loc[["a5", "a6", "o6"], "subject_source"] == "unresolved").all()


def test_summary_counts_and_purity(scenario):
    s = propagate_subjects(*scenario, mode="cluster").summary
    assert (s["n_direct"], s["n_propagated"], s["n_conflict_unassigned"], s["n_unresolved"]) == (5, 3, 1, 3)
    assert s["n_with_subject"] == 8
    assert s["n_conflict_clusters"] == 1
    assert s["n_purity_testable_clusters"] == 2  # c2 and c3 have >= 2 linked members
    assert s["purity_single_subject_fraction"] == 0.5


def test_cluster_report_lists_subjects(scenario):
    report = propagate_subjects(*scenario, mode="cluster").cluster_report.set_index("fuzzy_cluster_id")
    assert report.loc["c3", "subjects"] == "S3;S4"
    assert report.loc["c2", "cluster_size"] == 3 and report.loc["c2", "n_linked_members"] == 2


def test_images_absent_from_crosslink_are_unresolved():
    clusters = _clusters({"x": "c1", "y": "c1"})
    links = _links({"x": "S1"}).iloc[0:0]  # empty crosslink table
    s = propagate_subjects(clusters, links, mode="cluster").summary
    assert s["n_unresolved"] == 2 and s["purity_single_subject_fraction"] is None


def test_input_validation(scenario):
    clusters, links = scenario
    with pytest.raises(ValueError, match="missing columns"):
        propagate_subjects(clusters.drop(columns="fuzzy_cluster_id"), links, mode="cluster")
    with pytest.raises(ValueError, match="one row per image_uid"):
        propagate_subjects(pd.concat([clusters, clusters.iloc[:1]]), links, mode="cluster")


def test_class_consistency_by_source(scenario):
    result = propagate_subjects(*scenario, mode="cluster")
    kaggle_class = pd.Series({"o1": "Non", "a1": "Non", "a2": "Mild", "o2": "VM", "o3": "VM", "a3": "VM",
                              "o4": "Non", "o5": "Non"})
    subject_class = pd.Series({"S1": "Non", "S2": "VM", "S3": "Non", "S4": None})
    out = class_consistency(result.assignments, kaggle_class, subject_class).set_index("subject_source")
    assert out.loc["propagated", "n_checked"] == 3 and out.loc["propagated", "n_agree"] == 2  # a2 disagrees
    assert out.loc["direct", "n_checked"] == 4  # o5's subject S4 has no CDR class -> excluded


# --------------------------------------------------------------------------
# one-hop mode (default)
# --------------------------------------------------------------------------


def _pairs(edges, confirmed=True):
    return pd.DataFrame(
        [(a, b, confirmed) for a, b in edges], columns=["image_uid_a", "image_uid_b", "passes_confirmation"]
    )


def test_one_hop_inherits_only_from_direct_neighbours():
    # chain o1 - x - y inside one cluster: x touches the linked original, y only via x
    clusters = _clusters({"o1": "c1", "x": "c1", "y": "c1"})
    links = _links({"o1": "S1"})
    a = propagate_subjects(clusters, links, _pairs([("o1", "x"), ("x", "y")])).assignments.set_index("image_uid")
    assert a.loc["x", "subject_id"] == "S1" and a.loc["x", "subject_source"] == "propagated"
    assert a.loc["y", "subject_source"] == "unresolved"


def test_one_hop_ignores_unconfirmed_and_cross_cluster_edges():
    clusters = _clusters({"o1": "c1", "x": "c1", "z": "c2"})
    links = _links({"o1": "S1"})
    pairs = pd.concat([_pairs([("o1", "x")], confirmed=False), _pairs([("o1", "z")])])
    a = propagate_subjects(clusters, links, pairs).assignments.set_index("image_uid")
    assert a.loc["x", "subject_source"] == "unresolved"  # edge not confirmed
    assert a.loc["z", "subject_source"] == "unresolved"  # different fuzzy cluster (Louvain split them)


def test_one_hop_size_cap_blocks_propagation_in_large_clusters():
    members = {"o1": "big"} | {f"m{i}": "big" for i in range(25)}
    pairs = _pairs([("o1", f"m{i}") for i in range(25)])
    s_capped = propagate_subjects(_clusters(members), _links({"o1": "S1"}), pairs, max_cluster_size=20).summary
    s_open = propagate_subjects(_clusters(members), _links({"o1": "S1"}), pairs, max_cluster_size=100).summary
    assert s_capped["n_propagated"] == 0 and s_open["n_propagated"] == 25


def test_one_hop_conflict_when_neighbours_span_two_subjects():
    clusters = _clusters({"o1": "c1", "o2": "c1", "x": "c1"})
    links = _links({"o1": "S1", "o2": "S2"})
    a = propagate_subjects(clusters, links, _pairs([("o1", "x"), ("o2", "x")])).assignments.set_index("image_uid")
    assert a.loc["x", "subject_source"] == "conflict" and pd.isna(a.loc["x", "subject_id"])


def test_one_hop_requires_pairs_and_valid_mode(scenario):
    with pytest.raises(ValueError, match="needs the confirmed fuzzy pairs"):
        propagate_subjects(*scenario)
    with pytest.raises(ValueError, match="mode must be"):
        propagate_subjects(*scenario, mode="vote")


def test_cli_run_writes_assignments(tmp_path):
    import json

    from leakaudit.identity.build_subject_propagation import run

    root = tmp_path / "repo"
    (root / "configs/data").mkdir(parents=True)
    (root / "configs/data/kaggle_alzheimer_4class.yaml").write_text(
        "dataset_name: kaggle_alzheimer_4class\nraw_dir: data/raw/k\nprocessed_dir: data/processed/k\n"
    )
    processed = root / "data/processed/k"
    processed.mkdir(parents=True)
    pd.DataFrame({"image_uid": ["o1", "x", "y"], "class_label": ["NonDemented"] * 3}).to_csv(processed / "inventory.csv", index=False)
    _clusters({"o1": "c1", "x": "c1", "y": "c2"}).to_csv(processed / "fuzzy_clusters.csv", index=False)
    _pairs([("o1", "x")]).to_csv(processed / "fuzzy_candidate_pairs.csv", index=False)
    _links({"o1": "S1"}).assign(cdr=[0.0]).to_csv(processed / "oasis_crosslink.csv", index=False)

    summary = run(root)
    assert summary["n_direct"] == 1 and summary["n_propagated"] == 1 and summary["n_unresolved"] == 1
    out = pd.read_csv(processed / "subject_assignments.csv").set_index("image_uid")
    assert out.loc["x", "subject_id"] == "S1"
    written = json.loads((processed / "subject_propagation_summary.json").read_text())
    assert {r["subject_source"]: r["agreement"] for r in written["label_agreement_by_source"]} == {"direct": 1.0, "propagated": 1.0}

    (processed / "oasis_crosslink.csv").unlink()
    with pytest.raises(FileNotFoundError, match="oasis_crosslink.csv"):
        run(root)
