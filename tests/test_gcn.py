"""
tests/test_gcn.py
Tests for models/gcn.py — architecture and forward pass shape.
Uses small synthetic graphs, no dataset loading needed.
"""

import torch
import pytest

from models.gcn import GCN


def make_fake_data(n_nodes=20, in_dim=8, n_edges=40):
    return {
        "x":          torch.randn(n_nodes, in_dim),
        "edge_index": torch.randint(0, n_nodes, (2, n_edges)),
    }


def test_forward_output_shape():
    data = make_fake_data(n_nodes=20, in_dim=8)
    model = GCN(in_dim=8, hidden_dim=16, out_dim=4, num_layers=2)
    out = model(data)
    assert out.shape == (20, 4)


def test_num_layers_respected():
    model = GCN(in_dim=8, hidden_dim=16, out_dim=4, num_layers=3)
    assert len(model.convs) == 3


def test_single_layer():
    data = make_fake_data(in_dim=8)
    model = GCN(in_dim=8, hidden_dim=16, out_dim=5, num_layers=1)
    out = model(data)
    assert out.shape[1] == 5
    assert len(model.convs) == 1


def test_accepts_dict_and_object():
    """forward should work with dict or attribute-style data."""
    d = make_fake_data(in_dim=8)
    model = GCN(in_dim=8, hidden_dim=16, out_dim=4)

    out_dict = model(d)

    class Obj: pass
    o = Obj()
    o.x, o.edge_index = d["x"], d["edge_index"]
    out_obj = model(o)

    assert out_dict.shape == out_obj.shape


def test_dropout_only_in_training():
    """Eval mode should be deterministic; train mode may differ."""
    torch.manual_seed(0)
    data = make_fake_data(in_dim=8)
    model = GCN(in_dim=8, hidden_dim=16, out_dim=4, dropout=0.9)

    model.eval()
    out1 = model(data)
    out2 = model(data)
    assert torch.allclose(out1, out2)  # deterministic in eval


def test_parameters_exist():
    model = GCN(in_dim=8, hidden_dim=16, out_dim=4)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params > 0


def test_gradients_flow():
    data = make_fake_data(in_dim=8)
    model = GCN(in_dim=8, hidden_dim=16, out_dim=4)
    out = model(data)
    loss = out.sum()
    loss.backward()
    # at least one parameter should have a gradient
    assert any(p.grad is not None for p in model.parameters())