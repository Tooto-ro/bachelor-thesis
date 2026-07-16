"""
models/distmult.py
DistMult (Yang et al., 2015): trilinear scoring <e_h, e_r, e_t>.
Symmetric by construction (score(h,r,t) == score(t,r,h)).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistMult(nn.Module):
    LOSS = "bce"             # binary cross-entropy over pos/neg scores

    def __init__(self, num_entities: int, num_relations: int,
                 embedding_dim: int = 128):
        super().__init__()
        self.entity_embedding   = nn.Embedding(num_entities, embedding_dim)
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim)
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding.weight)

    def score(self, triples: torch.Tensor) -> torch.Tensor:
        h = self.entity_embedding(triples[:, 0])
        r = self.relation_embedding(triples[:, 1])
        t = self.entity_embedding(triples[:, 2])
        return (h * r * t).sum(dim=1)

    def loss(self, pos_triples: torch.Tensor,
             neg_triples: torch.Tensor) -> torch.Tensor:
        scores = torch.cat([self.score(pos_triples), self.score(neg_triples)])
        labels = torch.cat([torch.ones(len(pos_triples), device=scores.device),
                            torch.zeros(len(neg_triples), device=scores.device)])
        return F.binary_cross_entropy_with_logits(scores, labels)