"""
models/rgcn.py
Relational GCN (Schlichtkrull et al., 2018) for node classification.

Relational family: consumes the dict from datasets/relational.py —
uses edge_type to apply relation-specific weight matrices.

num_bases is fixed to None for the main comparison (full per-relation
weights, as in the validation benchmark); it can be made searchable later
via MODEL_SEARCH_EXTRAS.
"""

import torch
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv


def _get(data, key):
    if isinstance(data, dict):
        return data[key]
    return getattr(data, key)


class RGCN(torch.nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int,
                 num_relations: int, num_layers: int = 2,
                 dropout: float = 0.5, num_bases: int = None):
        super().__init__()
        self.dropout = dropout

        self.convs = torch.nn.ModuleList()
        if num_layers == 1:
            self.convs.append(RGCNConv(in_dim, out_dim, num_relations,
                                       num_bases=num_bases))
        else:
            self.convs.append(RGCNConv(in_dim, hidden_dim, num_relations,
                                       num_bases=num_bases))
            for _ in range(num_layers - 2):
                self.convs.append(RGCNConv(hidden_dim, hidden_dim,
                                           num_relations, num_bases=num_bases))
            self.convs.append(RGCNConv(hidden_dim, out_dim, num_relations,
                                       num_bases=num_bases))

    def forward(self, data):
        x          = _get(data, "x")
        edge_index = _get(data, "edge_index")
        edge_type  = _get(data, "edge_type")
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index, edge_type)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()