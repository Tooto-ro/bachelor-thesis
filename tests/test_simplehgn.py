"""
tests/test_simplehgn.py
Architecture tests for models/simplehgn.py on a small synthetic
heterogeneous graph with unequal per-type feature dimensions.
"""

import torch
import pytest

from models.simplehgn import SimpleHGN, SimpleHGNConv

N_CLASSES  = 3
FEAT_DIMS  = {"author": 12, "paper": 30, "venue": 1}
COUNTS     = {"author": 15, "paper": 25, "venue": 4}
EDGE_TYPES = [("author", "writes", "paper"),
              ("paper", "rev_writes", "author"),
              ("paper", "published_in", "venue")]
METADATA   = (list(FEAT_DIMS.keys()), EDGE_TYPES)
TARGET     = "author"


def het_data(seed=0):
    g = torch.Generator().manual_seed(seed)
    x_dict = {nt: torch.randn(COUNTS[nt], d, generator=g)
              for nt, d in FEAT_DIMS.items()}
    edge_index_dict = {
        (s, r, d): torch.stack([
            torch.randint(0, COUNTS[s], (40,), generator=g),
            torch.randint(0, COUNTS[d], (40,), generator=g),
        ]) for (s, r, d) in EDGE_TYPES
    }
    return {"x_dict": x_dict, "edge_index_dict": edge_index_dict}


def make_model(**kw):
    args = dict(feat_dims=FEAT_DIMS, hidden_dim=16, out_dim=N_CLASSES,
                metadata=METADATA, target=TARGET, num_layers=2,
                dropout=0.5, heads=2)
    args.update(kw)
    return SimpleHGN(**args)


def test_output_shape_is_target_nodes():
    assert make_model()(het_data()).shape == (COUNTS[TARGET], N_CLASSES)


@pytest.mark.parametrize("heads", [2, 4, 8])
def test_heads_variants(heads):
    model = make_model(heads=heads, num_layers=3)
    assert model(het_data()).shape == (COUNTS[TARGET], N_CLASSES)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_layer_count(n):
    model = make_model(num_layers=n)
    assert len(model.convs) == n
    assert model(het_data()).shape == (COUNTS[TARGET], N_CLASSES)


def test_output_l2_normalised():
    model = make_model()
    model.eval()
    norms = model(het_data()).norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_self_loop_edge_type_added():
    model = make_model()
    assert model.num_edge_types == len(EDGE_TYPES) + 1
    d = het_data()
    _, edge_type, _ = model._flatten(d["x_dict"], d["edge_index_dict"])
    n_nodes = sum(COUNTS.values())
    assert (edge_type == model.num_edge_types - 1).sum() == n_nodes


def test_per_type_projections_no_padding():
    model = make_model()
    for nt, dim in FEAT_DIMS.items():
        assert model.in_proj[nt].in_features == dim


def test_uses_edge_types():
    """Same structure, different relation labels -> different attention.
    (Two edges into the same target, so the edge-type term can't cancel
    out in the per-target softmax.)"""
    torch.manual_seed(0)
    conv = SimpleHGNConv(8, 4, num_edge_types=2, heads=2, dropout=0.0)
    conv.eval()
    x  = torch.randn(3, 8)
    ei = torch.tensor([[0, 1], [2, 2]])
    _, alpha_a = conv(x, ei, torch.tensor([0, 1]))
    _, alpha_b = conv(x, ei, torch.tensor([1, 0]))
    assert not torch.allclose(alpha_a, alpha_b)


def test_handles_missing_edge_type():
    """A relation removed by an ablation must not break the forward pass."""
    model = make_model()
    d = het_data()
    del d["edge_index_dict"][EDGE_TYPES[0]]
    assert model(d).shape == (COUNTS[TARGET], N_CLASSES)


def test_attention_residual():
    """beta mixes the previous layer's attention into the current one."""
    conv = SimpleHGNConv(8, 4, num_edge_types=2, heads=2, dropout=0.0,
                         beta=0.5)
    conv.eval()
    x  = torch.randn(5, 8)
    ei = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    et = torch.zeros(4, dtype=torch.long)
    _, alpha_plain = conv(x, ei, et)
    prev = torch.zeros_like(alpha_plain)
    _, alpha_mixed = conv(x, ei, et, prev_alpha=prev)
    assert torch.allclose(alpha_mixed, 0.5 * alpha_plain)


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


def test_attention_residual_across_head_counts():
    """Hidden layer (4 heads) -> output layer (1 head): the residual must
    average the previous heads instead of broadcasting to 4."""
    conv = SimpleHGNConv(8, 3, num_edge_types=2, heads=1, dropout=0.0)
    conv.eval()
    x  = torch.randn(5, 8)
    ei = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    et = torch.zeros(4, dtype=torch.long)
    prev = torch.rand(4, 4)                       # 4 heads from the layer before
    out, alpha = conv(x, ei, et, prev_alpha=prev)
    assert alpha.shape == (4, 1)
    assert out.shape == (5, 1, 3)


def test_isolated_target_type():
    """Self-loops keep every node type connected, so removing every relation
    into the target type must still work."""
    model = make_model()
    d = het_data()
    del d["edge_index_dict"][("author", "writes", "paper")]
    del d["edge_index_dict"][("paper", "rev_writes", "author")]
    out = model(d)
    assert out.shape == (COUNTS[TARGET], N_CLASSES)
    assert torch.isfinite(out).all()


def test_edge_type_with_zero_edges():
    model = make_model()
    d = het_data()
    d["edge_index_dict"][("paper", "rev_writes", "author")] = \
        torch.empty(2, 0, dtype=torch.long)
    out = model(d)
    assert out.shape == (COUNTS[TARGET], N_CLASSES)
    assert torch.isfinite(out).all()

# ── HGB reference details (fix 11) ─────────────────────────────────────────────

def test_first_layer_has_no_residual():
    for n in (1, 2, 3):
        model = make_model(num_layers=n)
        assert model.convs[0].res is None
        assert all(c.res is not None for c in model.convs[1:])


def test_returned_attention_is_detached():
    model = make_model()
    model.train()
    d = het_data()
    x = torch.cat([model.in_proj[nt](d["x_dict"][nt]) for nt in model.node_types])
    ei, et, _ = model._flatten(d["x_dict"], d["edge_index_dict"])
    _, alpha = model.convs[0](x, ei, et)
    assert not alpha.requires_grad


def test_dropout_applied_before_attention_mix():
    """With dropout=1 every current attention weight is dropped. Dropout
    before the mix leaves beta * prev; dropout after the mix would give 0."""
    conv = SimpleHGNConv(8, 4, num_edge_types=2, heads=2, dropout=1.0,
                         beta=0.5)
    conv.train()
    x  = torch.randn(5, 8)
    ei = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    et = torch.zeros(4, dtype=torch.long)
    prev = torch.rand(4, 2)
    _, alpha = conv(x, ei, et, prev_alpha=prev)
    assert torch.allclose(alpha, 0.5 * prev)