"""
tests/test_distmult.py
Tests for models/distmult.py — trilinear scoring, BCE loss, and the
model's characteristic symmetry.
"""

import torch

from models.distmult import DistMult

N_ENT, N_REL, DIM = 50, 4, 16


def triples(n=32):
    return torch.stack([
        torch.randint(0, N_ENT, (n,)),
        torch.randint(0, N_REL, (n,)),
        torch.randint(0, N_ENT, (n,)),
    ], dim=1)


def test_score_shape():
    model = DistMult(N_ENT, N_REL, embedding_dim=DIM)
    assert model.score(triples(32)).shape == (32,)


def test_symmetry():
    """DistMult is symmetric by construction: score(h,r,t) == score(t,r,h)."""
    model = DistMult(N_ENT, N_REL, embedding_dim=DIM)
    t   = triples(64)
    rev = t[:, [2, 1, 0]]
    assert torch.allclose(model.score(t), model.score(rev), atol=1e-5)


def test_loss_positive_scalar():
    model = DistMult(N_ENT, N_REL, embedding_dim=DIM)
    loss = model.loss(triples(32), triples(32))
    assert loss.dim() == 0
    assert loss.item() > 0    # BCE on random embeddings is never exactly 0


def test_loss_decreases_when_separated():
    """Loss must be lower when pos scores are high and neg scores low."""
    model = DistMult(N_ENT, N_REL, embedding_dim=DIM)
    with torch.no_grad():
        model.entity_embedding.weight[0] = 1.0    # h
        model.relation_embedding.weight[0] = 1.0  # r
        model.entity_embedding.weight[1] = 1.0    # t  -> pos score = DIM (high)
        model.entity_embedding.weight[2] = -1.0   # t' -> neg score = -DIM (low)
    pos = torch.tensor([[0, 0, 1]])
    neg_good = torch.tensor([[0, 0, 2]])
    separated = model.loss(pos, neg_good).item()
    confused  = model.loss(neg_good, pos).item()   # swapped
    assert separated < confused


def test_gradients_flow():
    model = DistMult(N_ENT, N_REL, embedding_dim=DIM)
    model.loss(triples(32), triples(32)).backward()
    assert model.entity_embedding.weight.grad is not None


def test_loss_marker():
    assert DistMult.LOSS == "bce"