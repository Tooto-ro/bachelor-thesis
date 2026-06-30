"""
datasets/relational.py
Converts a loaded HeteroData graph into a relational format for RGCN, RGAT.

Uses the same flattening as the homogeneous pipeline, but KEEPS the edge_type
tensor so each edge carries its relation ID. RGCNConv/RGATConv expect flat
(x, edge_index, edge_type) tensors, not a HeteroData dict.

Steps:
    1. Zero-pad all node feature matrices to d_max
    2. Call to_homogeneous() to flatten nodes + edges into one graph
    3. Keep the edge_type tensor (relation ID per edge)
    4. Build target_mask + expand train/val/test masks

Usage:
    from datasets.loader import load
    from datasets.relational import to_relational_input

    result = load("dblp")
    rel    = to_relational_input(result)

    # rel contains:
    #   x             — [total_nodes, d_max]
    #   edge_index    — [2, total_edges]
    #   edge_type     — [total_edges] long, relation ID per edge
    #   num_relations — int
    #   labels        — [n_target]
    #   target_mask   — [total_nodes] bool
    #   train_mask / val_mask / test_mask — [total_nodes] bool
    #   d_max, num_classes, n_total
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import torch

import config


def to_relational_input(result: dict) -> dict:
    """
    Convert a loader result dict into relational format for RGCN/RGAT.

    Args:
        result: dict returned by datasets.loader.load()

    Returns:
        dict with keys: x, edge_index, edge_type, num_relations, labels,
                        target_mask, train_mask, val_mask, test_mask,
                        d_max, num_classes, n_total
    """
    data       = result["data"]
    target     = result["target"]
    node_types = data.node_types

    # ── step 1: compute d_max and zero-pad all node features ───────────────────
    d_max = max(
        data[nt].x.shape[1]
        for nt in node_types
        if hasattr(data[nt], "x") and data[nt].x is not None
    )

    for nt in node_types:
        n = data[nt].num_nodes
        if hasattr(data[nt], "x") and data[nt].x is not None:
            x = data[nt].x.float()
            if x.shape[1] < d_max:
                pad        = torch.zeros(n, d_max - x.shape[1])
                data[nt].x = torch.cat([x, pad], dim=1)
            else:
                data[nt].x = x
        else:
            data[nt].x = torch.zeros(n, d_max)

    # ── step 2: flatten to a single graph (keeps edge_type) ────────────────────
    homo = data.to_homogeneous()
    # homo.x         — [total_nodes, d_max]
    # homo.edge_index— [2, total_edges]
    # homo.edge_type — [total_edges] relation ID per edge
    # homo.node_type — [total_nodes] node type ID per node

    num_relations = len(data.edge_types)

    # ── step 3: build target mask ──────────────────────────────────────────────
    target_type_id = data.node_types.index(target)
    target_mask    = homo.node_type == target_type_id

    # ── step 4: expand train/val/test masks to full node space ─────────────────
    n_total         = homo.x.shape[0]
    train_mask_full = torch.zeros(n_total, dtype=torch.bool)
    val_mask_full   = torch.zeros(n_total, dtype=torch.bool)
    test_mask_full  = torch.zeros(n_total, dtype=torch.bool)

    target_indices = target_mask.nonzero(as_tuple=True)[0]
    train_mask_full[target_indices] = result["train_mask"]
    val_mask_full[target_indices]   = result["val_mask"]
    test_mask_full[target_indices]  = result["test_mask"]

    return {
        "x":             homo.x,
        "edge_index":    homo.edge_index,
        "edge_type":     homo.edge_type,
        "num_relations": num_relations,
        "labels":        data[target].y,
        "target_mask":   target_mask,
        "train_mask":    train_mask_full,
        "val_mask":      val_mask_full,
        "test_mask":     test_mask_full,
        "d_max":         d_max,
        "num_classes":   config.DATASET_NUM_CLASSES[result["name"]],
        "n_total":       n_total,
    }