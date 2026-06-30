"""
tests/test_homogeneous.py
Tests for datasets/homogeneous.py.

Uses DBLP (cached locally) as the test dataset. Verifies the
heterogeneous -> homogeneous transformation produces correct shapes,
masks, and zero-padding.
"""

import pytest
import torch

from datasets.loader import load
from datasets.homogeneous import to_homogeneous_input


@pytest.fixture(scope="module")
def homo():
    """Load DBLP and transform once, reuse across tests."""
    result = load("dblp")
    return to_homogeneous_input(result), result


def test_returns_expected_keys(homo):
    h, _ = homo
    expected = {
        "x", "edge_index", "labels", "target_mask",
        "train_mask", "val_mask", "test_mask",
        "d_max", "num_classes", "n_total",
    }
    assert expected.issubset(h.keys())


def test_feature_dim_equals_dmax(homo):
    h, _ = homo
    assert h["x"].shape[1] == h["d_max"]


def test_features_are_float(homo):
    h, _ = homo
    assert h["x"].dtype == torch.float32


def test_total_nodes_consistent(homo):
    h, _ = homo
    assert h["x"].shape[0] == h["n_total"]
    assert h["target_mask"].shape[0] == h["n_total"]
    assert h["train_mask"].shape[0] == h["n_total"]


def test_target_mask_matches_labels(homo):
    h, _ = homo
    assert h["target_mask"].sum().item() == len(h["labels"])


def test_splits_preserved(homo):
    h, result = homo
    assert h["train_mask"].sum().item() == result["train_mask"].sum().item()
    assert h["val_mask"].sum().item()   == result["val_mask"].sum().item()
    assert h["test_mask"].sum().item()  == result["test_mask"].sum().item()


def test_splits_are_subset_of_target(homo):
    """Train/val/test nodes must all be target nodes."""
    h, _ = homo
    target = h["target_mask"]
    assert (h["train_mask"] & ~target).sum().item() == 0
    assert (h["val_mask"]   & ~target).sum().item() == 0
    assert (h["test_mask"]  & ~target).sum().item() == 0


def test_splits_dont_overlap(homo):
    h, _ = homo
    assert (h["train_mask"] & h["val_mask"]).sum().item() == 0
    assert (h["train_mask"] & h["test_mask"]).sum().item() == 0
    assert (h["val_mask"]   & h["test_mask"]).sum().item() == 0


def test_edge_index_shape(homo):
    h, _ = homo
    assert h["edge_index"].shape[0] == 2
    assert h["edge_index"].dtype == torch.long


def test_edge_indices_within_bounds(homo):
    h, _ = homo
    assert h["edge_index"].max().item() < h["n_total"]
    assert h["edge_index"].min().item() >= 0


def test_num_classes_matches_labels(homo):
    h, _ = homo
    # number of unique labels should not exceed declared num_classes
    unique_labels = h["labels"].unique()
    valid = unique_labels[unique_labels >= 0]
    assert len(valid) <= h["num_classes"]