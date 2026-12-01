"""
models/simplehgn.py
Simple-HGN (Lv et al., KDD 2021 — "Are we really making much progress?
Revisiting, benchmarking, and refining heterogeneous graph neural networks").

GAT extended with three changes (paper Sec. 6):
    1. learnable EDGE-TYPE embeddings inside the attention score
           e_ij = LeakyReLU( a^T [ W h_i || W h_j || W_r r_type(ij) ] )
    2. residual connections — on node representations (every layer) and on
       attention scores between layers:  a_l = (1-beta) a_l + beta a_{l-1}
    3. L2-normalised output embeddings

Consumes the un-flattened dicts from datasets/hetero.py (same as HGT):
per-node-type input projections map each type's OWN feature dim to
hidden_dim (no zero-padding), then the model flattens the graph internally
into one node set + typed edges, with self-loops as an extra edge type
(as in the official HGB implementation).

Reference implementation used for checking: github.com/THUDM/HGB (NC/benchmark).
Defaults follow it: edge_dim=64, negative_slope=0.05, beta=0.05. Three
details also match it exactly:
    - attention dropout is applied BEFORE the residual mix with the
      previous layer's attention
    - the attention handed to the next layer is detached (no gradient
      flows back through the attention residual)
    - the first layer has no node residual (hidden and output layers do)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import softmax


def _get(data, key):
    if isinstance(data, dict):
        return data[key]
    return getattr(data, key)


class SimpleHGNConv(nn.Module):
    """One Simple-HGN attention layer on a flattened, typed graph."""

    def __init__(self, in_dim: int, out_dim: int, num_edge_types: int,
                 edge_dim: int = 64, heads: int = 4, dropout: float = 0.5,
                 negative_slope: float = 0.05, beta: float = 0.05,
                 residual: bool = True):
        super().__init__()
        self.heads, self.out_dim = heads, out_dim
        self.dropout, self.negative_slope, self.beta = dropout, negative_slope, beta

        self.lin       = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.edge_emb  = nn.Embedding(num_edge_types, edge_dim)
        self.lin_edge  = nn.Linear(edge_dim, heads * edge_dim, bias=False)
        self.att_src   = nn.Parameter(torch.empty(1, heads, out_dim))
        self.att_dst   = nn.Parameter(torch.empty(1, heads, out_dim))
        self.att_edge  = nn.Parameter(torch.empty(1, heads, edge_dim))
        self.edge_dim  = edge_dim

        # node residual: identity if shapes match, else a projection;
        # None for the first layer (as in the HGB reference)
        if not residual:
            self.res = None
        elif in_dim == heads * out_dim:
            self.res = nn.Identity()
        else:
            self.res = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.reset_parameters()

    def reset_parameters(self):
        for lin in (self.lin, self.lin_edge):
            nn.init.xavier_normal_(lin.weight, gain=1.414)
        if isinstance(self.res, nn.Linear):
            nn.init.xavier_normal_(self.res.weight, gain=1.414)
        nn.init.xavier_normal_(self.edge_emb.weight, gain=1.414)
        for p in (self.att_src, self.att_dst, self.att_edge):
            nn.init.xavier_normal_(p, gain=1.414)

    def forward(self, x, edge_index, edge_type, prev_alpha=None):
        """x [N, in_dim] -> (out [N, heads, out_dim], alpha [E, heads]).
        The returned alpha is detached: it only feeds the next layer's
        attention residual."""
        N, H, C = x.size(0), self.heads, self.out_dim
        src, dst = edge_index

        h = self.lin(F.dropout(x, p=self.dropout, training=self.training))
        h = h.view(N, H, C)
        r = self.lin_edge(self.edge_emb.weight).view(-1, H, self.edge_dim)

        # attention logits: source term + destination term + edge-type term
        a_src  = (h * self.att_src).sum(-1)              # [N, H]
        a_dst  = (h * self.att_dst).sum(-1)              # [N, H]
        a_edge = (r * self.att_edge).sum(-1)             # [num_types, H]
        alpha  = a_src[src] + a_dst[dst] + a_edge[edge_type]
        alpha  = F.leaky_relu(alpha, self.negative_slope)
        alpha  = softmax(alpha, dst, num_nodes=N)        # normalise per target
        a = F.dropout(alpha, p=self.dropout, training=self.training)

        # attention residual across layers (after dropout, as in HGB). If the
        # previous layer had a different head count (hidden layers ->
        # single-head output layer), average its heads first.
        if prev_alpha is not None:
            if prev_alpha.size(1) != a.size(1):
                prev_alpha = prev_alpha.mean(dim=1, keepdim=True)
            a = (1 - self.beta) * a + self.beta * prev_alpha

        out = torch.zeros_like(h)
        out.index_add_(0, dst, h[src] * a.unsqueeze(-1))  # weighted sum

        # node residual (not on the first layer)
        if self.res is not None:
            out = out + self.res(x).view(N, H, C)
        return out, a.detach()


class SimpleHGN(nn.Module):
    def __init__(self, feat_dims: dict, hidden_dim: int, out_dim: int,
                 metadata: tuple, target: str, num_layers: int = 2,
                 dropout: float = 0.5, heads: int = 4, edge_dim: int = 64):
        super().__init__()
        self.target  = target
        self.dropout = dropout
        self.node_types, self.edge_types = list(metadata[0]), list(metadata[1])
        # +1 edge type for self-loops (official HGB implementation)
        self.num_edge_types = len(self.edge_types) + 1

        # per-type input projection: each type's own dim -> hidden_dim
        self.in_proj = nn.ModuleDict({
            nt: nn.Linear(feat_dims[nt], hidden_dim) for nt in self.node_types
        })

        # num_layers counts ALL attention layers incl. the output layer
        # (same convention as GAT/HGT); hidden layers concat heads, the
        # output layer uses a single head. Only the first layer has no
        # node residual (HGB reference).
        self.convs = nn.ModuleList()
        in_dim = hidden_dim
        for i in range(num_layers - 1):
            self.convs.append(SimpleHGNConv(in_dim, hidden_dim,
                                            self.num_edge_types, edge_dim,
                                            heads, dropout, residual=(i > 0)))
            in_dim = hidden_dim * heads
        self.convs.append(SimpleHGNConv(in_dim, out_dim, self.num_edge_types,
                                        edge_dim, heads=1, dropout=dropout,
                                        residual=(num_layers > 1)))

    def _flatten(self, x_dict, edge_index_dict):
        """Per-type dicts -> one node set + global edge_index + edge_type,
        plus self-loops as the extra last edge type."""
        offsets, offset = {}, 0
        for nt in self.node_types:
            offsets[nt] = offset
            offset += x_dict[nt].size(0)
        num_nodes = offset

        eis, ets = [], []
        for t, et in enumerate(self.edge_types):
            if et not in edge_index_dict:            # e.g. removed by an ablation
                continue
            src_t, _, dst_t = et
            ei = edge_index_dict[et]
            eis.append(torch.stack([ei[0] + offsets[src_t],
                                    ei[1] + offsets[dst_t]]))
            ets.append(torch.full((ei.size(1),), t, dtype=torch.long,
                                  device=ei.device))
        device = next(iter(x_dict.values())).device
        loop = torch.arange(num_nodes, device=device)
        eis.append(torch.stack([loop, loop]))
        ets.append(torch.full((num_nodes,), self.num_edge_types - 1,
                              dtype=torch.long, device=device))
        return torch.cat(eis, dim=1), torch.cat(ets), offsets

    def forward(self, data):
        x_dict          = _get(data, "x_dict")
        edge_index_dict = _get(data, "edge_index_dict")

        x = torch.cat([self.in_proj[nt](x_dict[nt]) for nt in self.node_types])
        edge_index, edge_type, offsets = self._flatten(x_dict, edge_index_dict)

        alpha = None
        for i, conv in enumerate(self.convs):
            h, alpha = conv(x, edge_index, edge_type, prev_alpha=alpha)
            if i < len(self.convs) - 1:
                x = F.elu(h.flatten(1))              # concat heads
            else:
                x = h.mean(1)                        # single output head

        start = offsets[self.target]
        logits = x[start:start + x_dict[self.target].size(0)]
        # L2-normalised output (paper Sec. 6)
        return logits / logits.norm(dim=1, keepdim=True).clamp(min=1e-12)

    def reset_parameters(self):
        for lin in self.in_proj.values():
            lin.reset_parameters()
        for conv in self.convs:
            conv.reset_parameters()