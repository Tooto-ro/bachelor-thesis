"""
datasets/hetero.py
Prepares a loaded HeteroData graph for models that consume heterogeneity
NATIVELY (HGT) — no flattening, no zero-padding.

Each node type keeps its own feature dimension (author 334-d, paper
4231-d, ...); featureless node types get a small learnable-input
placeholder of ones (the model's per-type input projection turns these
into learned type embeddings via its bias/weights).

Returns:
    x_dict          — {node_type: [n_type, d_type] float tensor}
    edge_index_dict — {(src, rel, dst): [2, E] long tensor}
    metadata        — (node_types, edge_types) as HGTConv expects
    target          — target node type name
    labels          — [n_target]
    train/val/test_mask — [n_target] bool (target-node space; the model
                      outputs target-node logits directly, so no
                      full-graph masks are needed)
    feat_dims       — {node_type: d_type}
    num_classes
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import torch

import config

# width of the placeholder feature for node types that have no features;
# the per-type input projection learns a representation from it
FEATURELESS_DIM = 1


def to_hetero_input(result: dict) -> dict:
    data       = result["data"]
    target     = result["target"]
    node_types = data.node_types

    x_dict, feat_dims = {}, {}
    for nt in node_types:
        n = data[nt].num_nodes
        if hasattr(data[nt], "x") and data[nt].x is not None:
            x = data[nt].x.float()
        else:
            # featureless type: constant input, projection learns the rest
            x = torch.ones(n, FEATURELESS_DIM)
        x_dict[nt]    = x
        feat_dims[nt] = x.shape[1]

    edge_index_dict = {et: data[et].edge_index for et in data.edge_types}

    return {
        "x_dict":          x_dict,
        "edge_index_dict": edge_index_dict,
        "metadata":        (list(data.node_types), list(data.edge_types)),
        "target":          target,
        "labels":          data[target].y,
        # the model outputs target-node logits directly, so target_mask is
        # all-True in target space — the trainer's masking then reduces to
        # identity and works unchanged
        "target_mask":     torch.ones(data[target].num_nodes,
                                      dtype=torch.bool),
        "train_mask":      result["train_mask"],
        "val_mask":        result["val_mask"],
        "test_mask":       result["test_mask"],
        "feat_dims":       feat_dims,
        "num_classes":     config.DATASET_NUM_CLASSES[result["name"]],
        "n_target":        data[target].num_nodes,
    }