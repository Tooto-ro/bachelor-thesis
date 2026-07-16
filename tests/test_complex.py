"""
tests/test_complex.py
Tests for models/complex.py — complex-space scoring, asymmetry (the reason
ComplEx exists), and the concatenated entity_embedding view for phase 2.
"""

import torch

from models.complex import ComplEx

N_ENT, N_REL, DIM = 50, 4, 16


def triples(n=32):
    return torch.stack([
        torch.randint(0, N_ENT, (n,)),
        torch.randint(0, N_REL, (n,)),
        torch.randint(0, N_ENT, (n,)),
    ], dim=1)


def test_score_shape():
    model = ComplEx(N_ENT, N_REL, embedding_dim=DIM)
    assert model.score(triples(32)).shape == (32,)


def test_asymmetry():
    """Unlike DistMult, ComplEx must be able to score (h,r,t) != (t,r,h)."""
    torch.manual_seed(0)
    model = ComplEx(N_ENT, N_REL, embedding_dim=DIM)
    t   = triples(64)
    rev = t[:, [2, 1, 0]]
    assert not torch.allclose(model.score(t), model.score(rev), atol=1e-4)


def test_entity_embedding_concat_shape():
    """entity_embedding must return [re | im] — double the complex dim."""
    model = ComplEx(N_ENT, N_REL, embedding_dim=DIM)
    ids = torch.arange(10)
    emb = model.entity_embedding(ids)
    assert emb.shape == (10, 2 * DIM)
    # .weight view must match too
    assert model.entity_embedding.weight.shape == (N_ENT, 2 * DIM)


def test_entity_embedding_concat_order():
    """First half must be the real part, second half the imaginary part."""
    model = ComplEx(N_ENT, N_REL, embedding_dim=DIM)
    ids = torch.arange(5)
    emb = model.entity_embedding(ids)
    assert torch.equal(emb[:, :DIM], model.ent_re(ids))
    assert torch.equal(emb[:, DIM:], model.ent_im(ids))


def test_loss_positive_scalar():
    model = ComplEx(N_ENT, N_REL, embedding_dim=DIM)
    loss = model.loss(triples(32), triples(32))
    assert loss.dim() == 0
    assert loss.item() > 0


def test_gradients_flow():
    model = ComplEx(N_ENT, N_REL, embedding_dim=DIM)
    model.loss(triples(32), triples(32)).backward()
    assert model.ent_re.weight.grad is not None
    assert model.ent_im.weight.grad is not None
    assert model.rel_re.weight.grad is not None
    assert model.rel_im.weight.grad is not None


def test_loss_marker():
    assert ComplEx.LOSS == "bce"