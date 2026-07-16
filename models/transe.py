"""
models/transe.py
TransE (Bordes et al., 2013): relations as translations in embedding space.
Score of a triple (h, r, t) = -|| e_h + e_r - e_t ||  (higher = more plausible)

Used in KGE phase 1 (link prediction on triples). Phase 2 reads the frozen
entity embeddings via .entity_embedding.
"""

import torch
import torch.nn as nn


class TransE(nn.Module):
    LOSS = "margin"          # margin ranking loss (literature standard)

    def __init__(self, num_entities: int, num_relations: int,
                 embedding_dim: int = 128, margin: float = 1.0):
        super().__init__()
        self.margin = margin
        self.entity_embedding   = nn.Embedding(num_entities, embedding_dim)
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim)
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding.weight)

    def score(self, triples: torch.Tensor) -> torch.Tensor:
        """triples [N, 3] -> scores [N]; higher = more plausible."""
        h = self.entity_embedding(triples[:, 0])
        r = self.relation_embedding(triples[:, 1])
        t = self.entity_embedding(triples[:, 2])
        return -torch.norm(h + r - t, p=2, dim=1)

    def loss(self, pos_triples: torch.Tensor,
             neg_triples: torch.Tensor) -> torch.Tensor:
        pos = self.score(pos_triples)
        neg = self.score(neg_triples)
        return torch.clamp(self.margin - pos + neg, min=0).mean()