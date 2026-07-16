"""
models/complex.py
ComplEx (Trouillon et al., 2016): DistMult in complex space —
score = Re(<e_h, e_r, conj(e_t)>). Handles asymmetric relations.

Implemented with two real embedding tables (real + imaginary parts).
.entity_embedding for phase 2 is the concatenation [real | imag].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ComplEx(nn.Module):
    LOSS = "bce"

    def __init__(self, num_entities: int, num_relations: int,
                 embedding_dim: int = 128):
        super().__init__()
        # embedding_dim is the COMPLEX dimension; real+imag each get dim
        self.ent_re = nn.Embedding(num_entities, embedding_dim)
        self.ent_im = nn.Embedding(num_entities, embedding_dim)
        self.rel_re = nn.Embedding(num_relations, embedding_dim)
        self.rel_im = nn.Embedding(num_relations, embedding_dim)
        for emb in [self.ent_re, self.ent_im, self.rel_re, self.rel_im]:
            nn.init.xavier_uniform_(emb.weight)

    @property
    def entity_embedding(self):
        """Concatenated [real | imag] view for the phase-2 classifier."""
        class _Concat:
            def __init__(s, re, im): s.re, s.im = re, im
            def __call__(s, idx):
                return torch.cat([s.re(idx), s.im(idx)], dim=-1)
            @property
            def weight(s):
                return torch.cat([s.re.weight, s.im.weight], dim=-1)
        return _Concat(self.ent_re, self.ent_im)

    def score(self, triples: torch.Tensor) -> torch.Tensor:
        h_re, h_im = self.ent_re(triples[:, 0]), self.ent_im(triples[:, 0])
        r_re, r_im = self.rel_re(triples[:, 1]), self.rel_im(triples[:, 1])
        t_re, t_im = self.ent_re(triples[:, 2]), self.ent_im(triples[:, 2])
        return (h_re * r_re * t_re
              + h_im * r_re * t_im
              + h_re * r_im * t_im
              - h_im * r_im * t_re).sum(dim=1)

    def loss(self, pos_triples: torch.Tensor,
             neg_triples: torch.Tensor) -> torch.Tensor:
        scores = torch.cat([self.score(pos_triples), self.score(neg_triples)])
        labels = torch.cat([torch.ones(len(pos_triples), device=scores.device),
                            torch.zeros(len(neg_triples), device=scores.device)])
        return F.binary_cross_entropy_with_logits(scores, labels)