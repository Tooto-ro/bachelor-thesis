"""
models/graphsage.py
GraphSAGE (Hamilton et al., 2017) for node classification.

Homogeneous family: consumes the dict from datasets/homogeneous.py.
Same uniform interface as GCN — forward(data) pulls x and edge_index.
"""

import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


def _get(data, key):
    if isinstance(data, dict):
        return data[key]
    return getattr(data, key)


class GraphSAGE(torch.nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int,
                 num_layers: int = 2, dropout: float = 0.5):
        super().__init__()
        self.dropout = dropout

        self.convs = torch.nn.ModuleList()
        if num_layers == 1:
            self.convs.append(SAGEConv(in_dim, out_dim))
        else:
            self.convs.append(SAGEConv(in_dim, hidden_dim))
            for _ in range(num_layers - 2):
                self.convs.append(SAGEConv(hidden_dim, hidden_dim))
            self.convs.append(SAGEConv(hidden_dim, out_dim))

    def forward(self, data):
        x          = _get(data, "x")
        edge_index = _get(data, "edge_index")
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()