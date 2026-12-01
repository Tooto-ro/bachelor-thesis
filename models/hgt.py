"""
models/hgt.py
Heterogeneous Graph Transformer (Hu et al., WWW 2020).

Consumes the un-flattened dicts from datasets/hetero.py. Per-node-type
input projections map each type's OWN feature dimension to hidden_dim
(no zero-padding anywhere), then HGTConv layers apply type- and
relation-aware attention. Output: logits for the TARGET node type only.

Node types with no incoming edges (e.g. after an ablation removes every
relation into them) get no output from HGTConv. They keep their previous
representation instead, so an isolated target type is classified from its
own projected features — the expected behaviour when the ablation removes
all neighbour information.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HGTConv


def _get(data, key):
    if isinstance(data, dict):
        return data[key]
    return getattr(data, key)


class HGT(nn.Module):
    def __init__(self, feat_dims: dict, hidden_dim: int, out_dim: int,
                 metadata: tuple, target: str, num_layers: int = 2,
                 dropout: float = 0.5, heads: int = 4):
        super().__init__()
        self.target  = target
        self.dropout = dropout

        # per-type input projection: each type's own dim -> hidden_dim
        self.in_proj = nn.ModuleDict({
            nt: nn.Linear(dim, hidden_dim) for nt, dim in feat_dims.items()
        })

        self.convs = nn.ModuleList([
            HGTConv(hidden_dim, hidden_dim, metadata, heads=heads)
            for _ in range(num_layers)
        ])

        self.out = nn.Linear(hidden_dim, out_dim)

    def forward(self, data):
        x_dict          = _get(data, "x_dict")
        edge_index_dict = _get(data, "edge_index_dict")

        h = {nt: F.relu(self.in_proj[nt](x)) for nt, x in x_dict.items()}
        for conv in self.convs:
            out = conv(h, edge_index_dict)
            # HGTConv returns None (or omits the key) for node types without
            # incoming messages: keep their previous representation
            h = {nt: (F.dropout(F.relu(out[nt]), p=self.dropout,
                                training=self.training)
                      if out.get(nt) is not None else h[nt])
                 for nt in h}
        return self.out(h[self.target])          # [n_target, num_classes]

    def reset_parameters(self):
        for lin in self.in_proj.values():
            lin.reset_parameters()
        for conv in self.convs:
            conv.reset_parameters()
        self.out.reset_parameters()