"""
tests/test_rgcn.py
Architecture tests for models/rgcn.py — relation-awareness and the
num_bases parameter-sharing option.
"""

import torch

from models.rgcn import RGCN

N_NODES, IN_DIM, N_CLASSES, N_RELS = 20, 8, 4, 3


def rel_data():
    return {
        "x":          torch.randn(N_NODES, IN_DIM),
        "edge_index": torch.randint(0, N_NODES, (2, 60)),
        "edge_type":  torch.randint(0, N_RELS, (60,)),
    }


def test_output_shape():
    model = RGCN(IN_DIM, 16, N_CLASSES, num_relations=N_RELS, num_layers=2)
    assert model(rel_data()).shape == (N_NODES, N_CLASSES)


def test_layer_counts():
    for n in [1, 2, 3]:
        m = RGCN(IN_DIM, 16, N_CLASSES, num_relations=N_RELS, num_layers=n)
        assert len(m.convs) == n


def test_uses_edge_type():
    """Different relation assignments must change the output — proves the
    model is relation-aware, not silently ignoring edge_type."""
    torch.manual_seed(0)
    model = RGCN(IN_DIM, 16, N_CLASSES, num_relations=N_RELS)
    model.eval()
    d1 = rel_data()
    d2 = dict(d1)
    d2["edge_type"] = (d1["edge_type"] + 1) % N_RELS
    assert not torch.allclose(model(d1), model(d2))


def test_num_bases_reduces_params():
    """Basis decomposition must shrink the parameter count."""
    full  = RGCN(IN_DIM, 64, N_CLASSES, num_relations=6, num_bases=None)
    based = RGCN(IN_DIM, 64, N_CLASSES, num_relations=6, num_bases=2)
    assert (sum(p.numel() for p in based.parameters())
            < sum(p.numel() for p in full.parameters()))


def test_num_bases_output_shape():
    model = RGCN(IN_DIM, 16, N_CLASSES, num_relations=N_RELS, num_bases=2)
    assert model(rel_data()).shape == (N_NODES, N_CLASSES)


def test_eval_deterministic():
    torch.manual_seed(0)
    model = RGCN(IN_DIM, 16, N_CLASSES, num_relations=N_RELS, dropout=0.9)
    model.eval()
    d = rel_data()
    assert torch.allclose(model(d), model(d))


def test_gradients_flow():
    model = RGCN(IN_DIM, 16, N_CLASSES, num_relations=N_RELS)
    model(rel_data()).sum().backward()
    assert any(p.grad is not None for p in model.parameters())