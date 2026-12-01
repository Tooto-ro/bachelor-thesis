"""
tests/test_hgt.py
Architecture tests for models/hgt.py on a small synthetic heterogeneous
graph with per-type feature dimensions (the un-padded regime).
"""

import torch
import pytest

from models.hgt import HGT

N_CLASSES = 3
FEAT_DIMS = {"author": 12, "paper": 30, "venue": 1}   # deliberately unequal
COUNTS    = {"author": 15, "paper": 25, "venue": 4}
EDGE_TYPES = [("author", "writes", "paper"),
              ("paper", "rev_writes", "author"),
              ("paper", "published_in", "venue")]
METADATA  = (list(FEAT_DIMS.keys()), EDGE_TYPES)
TARGET    = "author"


def het_data():
    x_dict = {nt: torch.randn(COUNTS[nt], d) for nt, d in FEAT_DIMS.items()}
    edge_index_dict = {
        (s, r, d): torch.stack([
            torch.randint(0, COUNTS[s], (40,)),
            torch.randint(0, COUNTS[d], (40,)),
        ]) for (s, r, d) in EDGE_TYPES
    }
    return {"x_dict": x_dict, "edge_index_dict": edge_index_dict}


def make_model(**kw):
    args = dict(feat_dims=FEAT_DIMS, hidden_dim=16, out_dim=N_CLASSES,
                metadata=METADATA, target=TARGET, num_layers=2,
                dropout=0.5, heads=2)
    args.update(kw)
    return HGT(**args)


def test_output_shape_is_target_nodes():
    model = make_model()
    out = model(het_data())
    assert out.shape == (COUNTS[TARGET], N_CLASSES)


def test_accepts_unequal_feature_dims():
    """The defining property: no padding, native per-type dims."""
    model = make_model()
    assert model(het_data()).shape[0] == COUNTS[TARGET]   # just must run


@pytest.mark.parametrize("heads", [2, 4, 8])
def test_heads_variants(heads):
    # HGTConv requires hidden_dim divisible by heads
    model = make_model(heads=heads, hidden_dim=16)
    assert model(het_data()).shape == (COUNTS[TARGET], N_CLASSES)


def test_layer_count():
    for n in [1, 2, 3]:
        assert len(make_model(num_layers=n).convs) == n


def test_per_type_projections_exist():
    model = make_model()
    assert set(model.in_proj.keys()) == set(FEAT_DIMS.keys())
    for nt, dim in FEAT_DIMS.items():
        assert model.in_proj[nt].in_features == dim


def test_eval_deterministic():
    torch.manual_seed(0)
    model = make_model(dropout=0.9)
    model.eval()
    d = het_data()
    assert torch.allclose(model(d), model(d))


def test_gradients_flow():
    model = make_model()
    model(het_data()).sum().backward()
    assert any(p.grad is not None for p in model.parameters())

# ── node types without incoming edges (ablations) ──────────────────────────────

def _without(*edge_types):
    d = het_data()
    for et in edge_types:
        del d["edge_index_dict"][et]
    return d


def test_isolated_target_type():
    """remove_edge_type:author-paper on DBLP leaves the target type with no
    edges at all; the model must still classify it (from its own features)."""
    model = make_model()
    d = _without(("author", "writes", "paper"),
                 ("paper", "rev_writes", "author"))
    out = model(d)
    assert out.shape == (COUNTS[TARGET], N_CLASSES)
    assert torch.isfinite(out).all()


def test_isolated_non_target_type():
    """venue only receives published_in edges; removing them isolates it."""
    model = make_model()
    out = model(_without(("paper", "published_in", "venue")))
    assert out.shape == (COUNTS[TARGET], N_CLASSES)


def test_edge_type_with_zero_edges():
    """Sparsify can leave an edge type present but empty."""
    model = make_model()
    d = het_data()
    d["edge_index_dict"][("paper", "rev_writes", "author")] = \
        torch.empty(2, 0, dtype=torch.long)
    out = model(d)
    assert out.shape == (COUNTS[TARGET], N_CLASSES)
    assert torch.isfinite(out).all()


def test_isolated_target_gradients_flow():
    """Training must still work: the target's projection and the output
    layer receive gradients even with no messages."""
    model = make_model()
    d = _without(("author", "writes", "paper"),
                 ("paper", "rev_writes", "author"))
    model(d).sum().backward()
    assert model.in_proj[TARGET].weight.grad is not None
    assert model.out.weight.grad is not None