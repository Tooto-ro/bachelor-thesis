"""
models/gcn.py
Graph Convolutional Network (Kipf & Welling, 2017) for node classification.

A plain torch.nn.Module. The trainer calls forward(data), where `data` is the
dict produced by datasets/homogeneous.py. The model pulls out what it needs
(x, edge_index) so the trainer never branches on model type.

Usage:
    from models.gcn import GCN

    model = GCN(in_dim=d_max, hidden_dim=64, out_dim=num_classes,
                num_layers=2, dropout=0.5)
    logits = model(data)          # data has .x / ["x"] and edge_index
"""

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


def _get(data, key):
    """Read a field from either a dict or an attribute-style object."""
    if isinstance(data, dict):
        return data[key]
    return getattr(data, key)


class GCN(torch.nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int,
                 num_layers: int = 2, dropout: float = 0.5):
        super().__init__()
        self.dropout    = dropout
        self.num_layers = num_layers

        self.convs = torch.nn.ModuleList()
        if num_layers == 1:
            self.convs.append(GCNConv(in_dim, out_dim))
        else:
            self.convs.append(GCNConv(in_dim, hidden_dim))
            for _ in range(num_layers - 2):
                self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.convs.append(GCNConv(hidden_dim, out_dim))

    def forward(self, data):
        x          = _get(data, "x")
        edge_index = _get(data, "edge_index")

        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            # activation + dropout on all but the last layer
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()