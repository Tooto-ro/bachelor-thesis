"""
tests/test_relational.py
Tests for datasets/relational.py.

Uses DBLP (cached locally). Verifies the relational transformation
produces correct shapes, relation IDs, masks, and that edge_type
carries one relation ID per edge.
"""

import pytest
import torch

from datasets.loader import load
from datasets.relational import to_relational_input


@pytest.fixture(scope="module")
def rel():
    """Load DBLP and transform once, reuse across tests."""
    result = load("dblp")
    return to_relational_input(result), result


def test_returns_expected_keys(rel):
    r, _ = rel
    expected = {
        "x", "edge_index", "edge_type", "num_relations", "labels",
        "target_mask", "train_mask", "val_mask", "test_mask",
        "d_max", "num_classes", "n_total",
    }
    assert expected.issubset(r.keys())


def test_feature_dim_equals_dmax(rel):
    r, _ = rel
    assert r["x"].shape[1] == r["d_max"]


def test_edge_type_one_per_edge(rel):
    r, _ = rel
    assert r["edge_type"].shape[0] == r["edge_index"].shape[1]


def test_edge_type_is_long(rel):
    r, _ = rel
    assert r["edge_type"].dtype == torch.long


def test_relation_ids_range(rel):
    """Relation IDs must be 0..num_relations-1, all present."""
    r, _ = rel
    unique_rels = sorted(r["edge_type"].unique().tolist())
    assert unique_rels == list(range(r["num_relations"]))


def test_num_relations_matches_dataset(rel):
    r, result = rel
    assert r["num_relations"] == len(result["data"].edge_types)


def test_target_mask_matches_labels(rel):
    r, _ = rel
    assert r["target_mask"].sum().item() == len(r["labels"])


def test_splits_preserved(rel):
    r, result = rel
    assert r["train_mask"].sum().item() == result["train_mask"].sum().item()
    assert r["val_mask"].sum().item()   == result["val_mask"].sum().item()
    assert r["test_mask"].sum().item()  == result["test_mask"].sum().item()


def test_splits_are_subset_of_target(rel):
    r, _ = rel
    target = r["target_mask"]
    assert (r["train_mask"] & ~target).sum().item() == 0
    assert (r["val_mask"]   & ~target).sum().item() == 0
    assert (r["test_mask"]  & ~target).sum().item() == 0


def test_splits_dont_overlap(rel):
    r, _ = rel
    assert (r["train_mask"] & r["val_mask"]).sum().item() == 0
    assert (r["train_mask"] & r["test_mask"]).sum().item() == 0
    assert (r["val_mask"]   & r["test_mask"]).sum().item() == 0


def test_edge_indices_within_bounds(rel):
    r, _ = rel
    assert r["edge_index"].max().item() < r["n_total"]
    assert r["edge_index"].min().item() >= 0


def test_total_nodes_consistent(rel):
    r, _ = rel
    assert r["x"].shape[0] == r["n_total"]
    assert r["target_mask"].shape[0] == r["n_total"]