"""
tests/test_hetero.py
Tests for datasets/hetero.py — the native-HeteroData pipeline (no
flattening, no zero-padding). Uses DBLP (cached locally).
"""

import pytest
import torch

from datasets.loader import load
from datasets.hetero import to_hetero_input, FEATURELESS_DIM


@pytest.fixture(scope="module")
def het():
    result = load("dblp")
    return to_hetero_input(result), result


def test_returns_expected_keys(het):
    h, _ = het
    expected = {"x_dict", "edge_index_dict", "metadata", "target", "labels",
                "target_mask", "train_mask", "val_mask", "test_mask",
                "feat_dims", "num_classes", "n_target"}
    assert expected.issubset(h.keys())


def test_no_zero_padding(het):
    """Each node type must KEEP its own dimension — the whole point."""
    h, result = het
    data = result["data"]
    dims = {nt: h["x_dict"][nt].shape[1] for nt in h["x_dict"]}
    # author 334, paper 4231 on DBLP — must differ (no shared d_max)
    assert len(set(dims.values())) > 1


def test_featureless_types_get_placeholder(het):
    """DBLP's conference type has no features -> constant placeholder."""
    h, _ = het
    assert h["x_dict"]["conference"].shape[1] == FEATURELESS_DIM
    assert (h["x_dict"]["conference"] == 1.0).all()


def test_feat_dims_match_x_dict(het):
    h, _ = het
    for nt, x in h["x_dict"].items():
        assert h["feat_dims"][nt] == x.shape[1]


def test_edge_index_dict_covers_all_edge_types(het):
    h, result = het
    assert set(h["edge_index_dict"].keys()) == set(result["data"].edge_types)


def test_metadata_shape(het):
    h, result = het
    node_types, edge_types = h["metadata"]
    assert set(node_types) == set(result["data"].node_types)
    assert set(edge_types) == set(result["data"].edge_types)


def test_masks_in_target_space(het):
    """Masks are target-node space; target_mask all-True (model outputs
    target logits directly, trainer masking reduces to identity)."""
    h, result = het
    n = h["n_target"]
    assert h["target_mask"].shape[0] == n
    assert h["target_mask"].all()
    assert h["train_mask"].shape[0] == n
    assert h["train_mask"].sum() == result["train_mask"].sum()


def test_splits_dont_overlap(het):
    h, _ = het
    assert (h["train_mask"] & h["val_mask"]).sum() == 0
    assert (h["train_mask"] & h["test_mask"]).sum() == 0
    assert (h["val_mask"]   & h["test_mask"]).sum() == 0