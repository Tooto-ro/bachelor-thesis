"""
models/gat.py
Graph Attention Network (Velickovic et al., 2018) for node classification.

Homogeneous family: consumes the dict from datasets/homogeneous.py.

heads is a searchable hyperparameter (MODEL_SEARCH_EXTRAS in config):
hidden layers use `heads` attention heads with concatenation, so their
output width is hidden_dim * heads; the final layer uses 1 head (standard
GAT design) to produce num_classes logits.
"""

import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv


def _get(data, key):
    if isinstance(data, dict):
        return data[key]
    return getattr(data, key)


class GAT(torch.nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int,
                 num_layers: int = 2, dropout: float = 0.5, heads: int = 4):
        super().__init__()
        self.dropout = dropout

        self.convs = torch.nn.ModuleList()
        if num_layers == 1:
            self.convs.append(GATConv(in_dim, out_dim, heads=1,
                                      dropout=dropout))
        else:
            self.convs.append(GATConv(in_dim, hidden_dim, heads=heads,
                                      dropout=dropout))
            for _ in range(num_layers - 2):
                self.convs.append(GATConv(hidden_dim * heads, hidden_dim,
                                          heads=heads, dropout=dropout))
            self.convs.append(GATConv(hidden_dim * heads, out_dim,
                                      heads=1, dropout=dropout))

    def forward(self, data):
        x          = _get(data, "x")
        edge_index = _get(data, "edge_index")
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.elu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()