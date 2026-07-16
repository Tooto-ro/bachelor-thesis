"""
tests/test_gat.py
Architecture tests for models/gat.py, including the searchable heads
hyperparameter.
"""

import torch
import pytest

from models.gat import GAT

N_NODES, IN_DIM, N_CLASSES = 20, 8, 4


def homo_data():
    return {
        "x":          torch.randn(N_NODES, IN_DIM),
        "edge_index": torch.randint(0, N_NODES, (2, 60)),
    }


def test_output_shape():
    model = GAT(IN_DIM, 16, N_CLASSES, num_layers=2, heads=4)
    assert model(homo_data()).shape == (N_NODES, N_CLASSES)


@pytest.mark.parametrize("heads", [2, 4, 8])
def test_heads_variants(heads):
    """All searchable head counts must produce correct output shape."""
    model = GAT(IN_DIM, 16, N_CLASSES, num_layers=3, heads=heads)
    assert model(homo_data()).shape == (N_NODES, N_CLASSES)


def test_single_layer():
    model = GAT(IN_DIM, 16, N_CLASSES, num_layers=1, heads=4)
    out = model(homo_data())
    assert out.shape == (N_NODES, N_CLASSES)
    assert len(model.convs) == 1


def test_more_heads_more_params():
    """heads directly grows the parameter count (energy-relevant)."""
    p2 = sum(p.numel() for p in GAT(IN_DIM, 16, N_CLASSES, heads=2).parameters())
    p8 = sum(p.numel() for p in GAT(IN_DIM, 16, N_CLASSES, heads=8).parameters())
    assert p8 > p2


def test_final_layer_single_head():
    """Standard GAT: last layer uses 1 head so logits width = num_classes."""
    model = GAT(IN_DIM, 16, N_CLASSES, num_layers=2, heads=8)
    assert model.convs[-1].heads == 1


def test_eval_deterministic():
    torch.manual_seed(0)
    model = GAT(IN_DIM, 16, N_CLASSES, heads=4, dropout=0.9)
    model.eval()
    d = homo_data()
    assert torch.allclose(model(d), model(d))


def test_gradients_flow():
    model = GAT(IN_DIM, 16, N_CLASSES, heads=4)
    model(homo_data()).sum().backward()
    assert any(p.grad is not None for p in model.parameters())