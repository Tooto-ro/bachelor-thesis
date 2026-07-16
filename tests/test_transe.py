"""
tests/test_transe.py
Tests for models/transe.py — scoring, margin loss, translation property.
Synthetic triples only, fast.
"""

import torch

from models.transe import TransE

N_ENT, N_REL, DIM = 50, 4, 16


def triples(n=32):
    return torch.stack([
        torch.randint(0, N_ENT, (n,)),
        torch.randint(0, N_REL, (n,)),
        torch.randint(0, N_ENT, (n,)),
    ], dim=1)


def test_score_shape():
    model = TransE(N_ENT, N_REL, embedding_dim=DIM)
    assert model.score(triples(32)).shape == (32,)


def test_scores_are_negative_distances():
    """TransE score = -||h+r-t||, so scores must be <= 0."""
    model = TransE(N_ENT, N_REL, embedding_dim=DIM)
    assert (model.score(triples(64)) <= 0).all()


def test_perfect_translation_scores_zero():
    """If e_t == e_h + e_r exactly, the score must be 0 (the maximum)."""
    model = TransE(N_ENT, N_REL, embedding_dim=DIM)
    with torch.no_grad():
        model.entity_embedding.weight[1] = (model.entity_embedding.weight[0]
                                            + model.relation_embedding.weight[0])
    t = torch.tensor([[0, 0, 1]])
    assert torch.isclose(model.score(t), torch.tensor(0.0), atol=1e-5)


def test_loss_positive_scalar():
    model = TransE(N_ENT, N_REL, embedding_dim=DIM)
    loss = model.loss(triples(32), triples(32))
    assert loss.dim() == 0
    assert loss.item() >= 0


def test_loss_zero_when_margin_satisfied():
    """If positives outscore negatives by > margin, loss must be 0."""
    model = TransE(N_ENT, N_REL, embedding_dim=DIM, margin=1.0)
    with torch.no_grad():
        # make entity 1 a perfect translation of (0, rel 0)  -> pos score 0
        model.entity_embedding.weight[1] = (model.entity_embedding.weight[0]
                                            + model.relation_embedding.weight[0])
        # make entity 2 far away  -> very negative neg score
        model.entity_embedding.weight[2] = 100.0
    pos = torch.tensor([[0, 0, 1]])
    neg = torch.tensor([[0, 0, 2]])
    assert model.loss(pos, neg).item() == 0.0


def test_gradients_flow():
    model = TransE(N_ENT, N_REL, embedding_dim=DIM)
    model.loss(triples(32), triples(32)).backward()
    assert model.entity_embedding.weight.grad is not None
    assert model.relation_embedding.weight.grad is not None


def test_loss_marker():
    assert TransE.LOSS == "margin"