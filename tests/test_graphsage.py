"""
tests/test_graphsage.py
Architecture tests for models/graphsage.py.
Small synthetic graphs — fast, no datasets/DB/MinIO needed.
"""

import torch

from models.graphsage import GraphSAGE

N_NODES, IN_DIM, N_CLASSES = 20, 8, 4


def homo_data():
    return {
        "x":          torch.randn(N_NODES, IN_DIM),
        "edge_index": torch.randint(0, N_NODES, (2, 60)),
    }


def test_output_shape():
    model = GraphSAGE(IN_DIM, 16, N_CLASSES, num_layers=2)
    assert model(homo_data()).shape == (N_NODES, N_CLASSES)


def test_layer_counts():
    for n in [1, 2, 3]:
        assert len(GraphSAGE(IN_DIM, 16, N_CLASSES, num_layers=n).convs) == n


def test_accepts_dict_and_object():
    d = homo_data()
    model = GraphSAGE(IN_DIM, 16, N_CLASSES)

    class Obj: pass
    o = Obj()
    o.x, o.edge_index = d["x"], d["edge_index"]

    assert model(d).shape == model(o).shape


def test_eval_deterministic():
    torch.manual_seed(0)
    model = GraphSAGE(IN_DIM, 16, N_CLASSES, dropout=0.9)
    model.eval()
    d = homo_data()
    assert torch.allclose(model(d), model(d))


def test_parameters_exist():
    model = GraphSAGE(IN_DIM, 16, N_CLASSES)
    assert sum(p.numel() for p in model.parameters()) > 0


def test_gradients_flow():
    model = GraphSAGE(IN_DIM, 16, N_CLASSES)
    model(homo_data()).sum().backward()
    assert any(p.grad is not None for p in model.parameters())