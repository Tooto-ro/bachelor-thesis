"""
datasets/kge.py
Converts a loaded HeteroData graph into triples for KGE models
(TransE, DistMult, ComplEx).

KGE has two training phases:
    Phase 1: learn entity + relation embeddings from triples (link prediction)
    Phase 2: freeze embeddings, train an MLP classifier on node labels

This module produces both:
    - triples (head_id, relation_id, tail_id) split 90/5/5 for phase 1
    - a sample_negatives() helper for contrastive training
    - labels + the standard 60/20/20 node split for phase 2

Entity IDs are GLOBAL — same offsetting scheme as relational.py, so an
embedding table of size num_entities covers all node types.

Usage:
    from datasets.loader import load
    from datasets.kge import to_kge_input, sample_negatives

    result = load("dblp")
    kge    = to_kge_input(result)

    # phase 1 training:
    pos = kge["train_triples"]                       # [N, 3]
    neg = sample_negatives(pos, kge["num_entities"]) # [N, 3]

    # phase 2 training:
    labels      = kge["labels"]
    train_mask  = kge["train_mask"]   # node-level, indexes into target entities
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import torch

import config

# triple split for phase 1 (link prediction needs many training edges)
TRIPLE_SPLIT = (0.90, 0.05, 0.05)


def to_kge_input(result: dict, seed: int = 42) -> dict:
    """
    Convert a loader result dict into KGE format.

    Returns dict with keys:
        train_triples, val_triples, test_triples — [N, 3] long (h, r, t)
        num_entities    — total nodes (size of entity embedding table)
        num_relations   — total edge types (size of relation embedding table)
        labels          — [n_target] target node labels
        target_offset   — global ID where target entities start
        n_target        — number of target nodes
        train_mask, val_mask, test_mask — node-level masks for phase 2
        num_classes
    """
    data       = result["data"]
    target     = result["target"]
    node_types = data.node_types
    edge_types = data.edge_types

    # ── global node ID offsets (same scheme as relational.py) ──────────────────
    node_offsets = {}
    offset       = 0
    for nt in node_types:
        node_offsets[nt] = offset
        offset += data[nt].num_nodes
    num_entities = offset

    # ── build all triples with global entity IDs ───────────────────────────────
    rel_id     = {et: i for i, et in enumerate(edge_types)}
    all_triples = []

    for et in edge_types:
        src_type, _, dst_type = et
        edge_index = data[et].edge_index
        h = edge_index[0] + node_offsets[src_type]   # global head IDs
        t = edge_index[1] + node_offsets[dst_type]   # global tail IDs
        r = torch.full((edge_index.shape[1],), rel_id[et], dtype=torch.long)
        triples = torch.stack([h, r, t], dim=1)      # [E, 3]
        all_triples.append(triples)

    all_triples = torch.cat(all_triples, dim=0)      # [total_edges, 3]
    num_relations = len(edge_types)

    # ── shuffle + split triples 90/5/5 for phase 1 ─────────────────────────────
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(all_triples.shape[0], generator=g)
    all_triples = all_triples[perm]

    n = all_triples.shape[0]
    n_train = int(n * TRIPLE_SPLIT[0])
    n_val   = int(n * TRIPLE_SPLIT[1])

    train_triples = all_triples[:n_train]
    val_triples   = all_triples[n_train:n_train + n_val]
    test_triples  = all_triples[n_train + n_val:]

    # ── phase 2: labels + node split (unchanged 60/20/20) ──────────────────────
    return {
        "train_triples": train_triples,
        "val_triples":   val_triples,
        "test_triples":  test_triples,
        "num_entities":  num_entities,
        "num_relations": num_relations,
        "labels":        data[target].y,
        "target_offset": node_offsets[target],
        "n_target":      data[target].num_nodes,
        "train_mask":    result["train_mask"],
        "val_mask":      result["val_mask"],
        "test_mask":     result["test_mask"],
        "num_classes":   config.DATASET_NUM_CLASSES[result["name"]],
    }


def sample_negatives(pos_triples: torch.Tensor, num_entities: int,
                     seed: int = None) -> torch.Tensor:
    """
    Generate negative triples by corrupting head or tail of each positive.

    For each positive (h, r, t), randomly replace either h or t with a
    random entity, keeping r fixed. Returns a tensor of the same shape.

    Args:
        pos_triples : [N, 3] tensor of positive (h, r, t) triples
        num_entities: total number of entities (for random replacement)
        seed        : optional seed for reproducibility

    Returns:
        [N, 3] tensor of corrupted (negative) triples
    """
    gen = None
    if seed is not None:
        gen = torch.Generator(device=pos_triples.device).manual_seed(seed)

    neg = pos_triples.clone()
    n   = neg.shape[0]

    # for each triple, flip a coin: corrupt head (0) or tail (2)
    corrupt_head = torch.randint(0, 2, (n,), generator=gen,
                                 device=pos_triples.device).bool()
    random_entities = torch.randint(0, num_entities, (n,), generator=gen,
                                    device=pos_triples.device)

    neg[corrupt_head, 0]  = random_entities[corrupt_head]   # corrupt head
    neg[~corrupt_head, 2] = random_entities[~corrupt_head]  # corrupt tail

    return neg