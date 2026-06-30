"""
datasets/homogeneous.py
Converts a loaded HeteroData graph into a homogeneous format for GCN, GraphSAGE, GAT.

Steps:
    1. Zero-pad all node feature matrices to d_max
    2. Call PyG's to_homogeneous() to collapse into a single graph
    3. Build a target_mask to identify which nodes to classify

Usage:
    from datasets.loader import load
    from datasets.homogeneous import to_homogeneous_input

    result = load("dblp")
    homo   = to_homogeneous_input(result)

    # homo contains:
    #   x            — [total_nodes, d_max] float tensor
    #   edge_index   — [2, total_edges] long tensor
    #   labels       — [n_target] long tensor
    #   target_mask  — [total_nodes] bool tensor (True = target node)
    #   train_mask   — [total_nodes] bool tensor
    #   val_mask     — [total_nodes] bool tensor
    #   test_mask    — [total_nodes] bool tensor
    #   d_max        — int
    #   num_classes  — int
    #   n_total      — int, total nodes
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import torch
from torch_geometric.data import HeteroData

import config


def to_homogeneous_input(result: dict) -> dict:
    """
    Convert a loader result dict into homogeneous format.

    Args:
        result: dict returned by datasets.loader.load()
                must contain keys: data, target, train_mask, val_mask, test_mask

    Returns:
        dict with keys: x, edge_index, labels, target_mask,
                        train_mask, val_mask, test_mask,
                        d_max, num_classes, n_total
    """
    data       = result["data"]
    target     = result["target"]
    node_types = data.node_types

    # ── step 1: compute d_max across all node types ────────────────────────────
    d_max = max(
        data[nt].x.shape[1]
        for nt in node_types
        if hasattr(data[nt], "x") and data[nt].x is not None
    )

    # ── step 2: zero-pad all node feature matrices to d_max ───────────────────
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
            # featureless node type — all zeros
            data[nt].x = torch.zeros(n, d_max)

    # ── step 3: collapse to homogeneous graph ──────────────────────────────────
    homo = data.to_homogeneous()
    # homo.node_type — integer tensor mapping each node to its original type
    # homo.x         — [total_nodes, d_max]
    # homo.edge_index— [2, total_edges]

    # ── step 4: build target mask ──────────────────────────────────────────────
    # find the integer ID assigned to the target node type by to_homogeneous()
    target_type_id  = data.node_types.index(target)
    target_mask     = homo.node_type == target_type_id   # [total_nodes] bool

    # ── step 5: expand train/val/test masks to full node space ─────────────────
    # original masks are [n_target] — need [total_nodes] with False everywhere else
    n_total      = homo.x.shape[0]
    train_mask_full = torch.zeros(n_total, dtype=torch.bool)
    val_mask_full   = torch.zeros(n_total, dtype=torch.bool)
    test_mask_full  = torch.zeros(n_total, dtype=torch.bool)

    target_indices = target_mask.nonzero(as_tuple=True)[0]
    train_mask_full[target_indices] = result["train_mask"]
    val_mask_full[target_indices]   = result["val_mask"]
    test_mask_full[target_indices]  = result["test_mask"]

    return {
        "x":           homo.x,
        "edge_index":  homo.edge_index,
        "labels":      data[target].y,
        "target_mask": target_mask,
        "train_mask":  train_mask_full,
        "val_mask":    val_mask_full,
        "test_mask":   test_mask_full,
        "d_max":       d_max,
        "num_classes": config.DATASET_NUM_CLASSES[result["name"]],
        "n_total":     n_total,
    }