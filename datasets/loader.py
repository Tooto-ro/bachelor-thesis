"""
datasets/loader.py — Downloads and loads heterogeneous graph datasets.

Applies a stratified 60/20/20 split on target nodes and caches the split
indices to disk so every model uses identical train/val/test nodes.

Set ACTIVE_DATASET to load a single dataset, or None to load all.

Usage:
    python datasets/loader.py
"""

import os
import sys
from pathlib import Path
import torch
from torch_geometric.datasets import DBLP, HGBDataset
from sklearn.model_selection import StratifiedShuffleSplit
import numpy as np
sys.path.append(str(Path(__file__).parent.parent))
import config

# flag for testing ("dblp", "acm", "imdb", "ogb-mag")
ACTIVE_DATASET = "dblp"

# paths
RAW_DIR   = Path("data/raw")
CACHE_DIR = Path(config.DATA_CACHE_DIR)

RAW_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# split

def make_splits(labels: torch.Tensor, dataset_name: str) -> dict:
    """
    Create or load stratified 60/20/20 splits for target nodes.
    Splits are cached to disk — loaded from cache if they already exist.

    Returns dict with keys: train_mask, val_mask, test_mask (bool tensors)
    """
    cache_path = CACHE_DIR / f"{dataset_name}_splits.pt"

    if cache_path.exists():
        print(f"  Loading cached splits from {cache_path}")
        return torch.load(cache_path)

    print(f"  Computing stratified splits for {dataset_name}...")

    n      = len(labels)
    y      = labels.numpy()

    # filter out nodes with invalid labels (e.g. -1 for unlabeled in IMDB)
    valid_idx = np.where(y >= 0)[0]
    y_valid   = y[valid_idx]

    # 60% train, 40% temp
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.4, random_state=42)
    train_rel, temp_rel = next(sss1.split(valid_idx, y_valid))
    train_idx = valid_idx[train_rel]
    temp_idx  = valid_idx[temp_rel]

    # split temp 50/50 → 20% val, 20% test
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    val_rel, test_rel = next(sss2.split(temp_idx, y_valid[temp_rel]))
    val_idx  = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask   = torch.zeros(n, dtype=torch.bool)
    test_mask  = torch.zeros(n, dtype=torch.bool)

    train_mask[train_idx] = True
    val_mask[val_idx]     = True
    test_mask[test_idx]   = True

    splits = {
        "train_mask": train_mask,
        "val_mask":   val_mask,
        "test_mask":  test_mask,
    }

    torch.save(splits, cache_path)
    print(f"  Splits cached to {cache_path}")

    return splits


# loaders 
def load_dblp() -> dict:
    print("Loading DBLP...")
    dataset    = DBLP(root=str(RAW_DIR / "dblp"))
    data       = dataset[0]
    target     = config.DATASET_TARGET_NODE["dblp"]
    labels     = data[target].y
    splits     = make_splits(labels, "dblp")
    data[target].train_mask = splits["train_mask"]
    data[target].val_mask   = splits["val_mask"]
    data[target].test_mask  = splits["test_mask"]
    print(f"  DBLP loaded. Target: {target} | Classes: {config.DATASET_NUM_CLASSES['dblp']}")
    return {"name": "dblp", "data": data, "target": target, **splits}

def load_acm() -> dict:
    print("Loading ACM...")
    dataset    = HGBDataset(root=str(RAW_DIR / "acm"), name="acm")
    data       = dataset[0]
    target     = config.DATASET_TARGET_NODE["acm"]
    labels     = data[target].y
    splits     = make_splits(labels, "acm")
    data[target].train_mask = splits["train_mask"]
    data[target].val_mask   = splits["val_mask"]
    data[target].test_mask  = splits["test_mask"]
    print(f"  ACM loaded. Target: {target} | Classes: {config.DATASET_NUM_CLASSES['acm']}")
    return {"name": "acm", "data": data, "target": target, **splits}

def load_imdb() -> dict:
    print("Loading IMDB...")
    dataset    = HGBDataset(root=str(RAW_DIR / "imdb"), name="imdb")
    data       = dataset[0]
    target     = config.DATASET_TARGET_NODE["imdb"]

    # IMDB labels are [N, 5] binary — first 3 cols are genre (action, comedy, drama)
    # rows where all 3 genre cols are 0 are unlabeled
    raw_labels  = data[target].y          # [N, 5]
    genre_cols  = raw_labels[:, :3]       # [N, 3] — action, comedy, drama
    # single-class label: argmax of genre cols (-1 for unlabeled)
    labeled_mask = genre_cols.sum(dim=1) > 0
    class_labels = torch.full((len(raw_labels),), -1, dtype=torch.long)
    class_labels[labeled_mask] = genre_cols[labeled_mask].argmax(dim=1)

    # store both — class_labels for splitting/classification, raw for inspection
    data[target].y_multilabel = genre_cols   # [N, 3] binary
    data[target].y            = class_labels # [N] int, -1 = unlabeled

    splits     = make_splits(class_labels, "imdb")
    data[target].train_mask = splits["train_mask"]
    data[target].val_mask   = splits["val_mask"]
    data[target].test_mask  = splits["test_mask"]
    print(f"  IMDB loaded. Target: {target} | Classes: {config.DATASET_NUM_CLASSES['imdb']}")
    return {"name": "imdb", "data": data, "target": target, **splits}


def load_ogbmag() -> dict:
    print("Loading OGB-MAG...")
    try:
        from ogb.nodeproppred import PygNodePropPredDataset
    except ImportError:
        print("  ERROR: ogb not installed. Run: pip install ogb")
        return None

    dataset = PygNodePropPredDataset("ogbn-mag", root=str(RAW_DIR / "ogb-mag"))
    raw     = dataset[0]

    # OGB-MAG returns a flat Data object with dict attributes
    # convert to HeteroData so the rest of the pipeline is consistent
    from torch_geometric.data import HeteroData
    data = HeteroData()

    # node features and counts
    for node_type, n_nodes in raw.num_nodes_dict.items():
        data[node_type].num_nodes = n_nodes
        if node_type in raw.x_dict:
            data[node_type].x = raw.x_dict[node_type]

    # labels on paper nodes
    data["paper"].y = raw.y_dict["paper"].squeeze()

    # edges
    for edge_type, edge_index in raw.edge_index_dict.items():
        data[edge_type].edge_index = edge_index

    target = config.DATASET_TARGET_NODE["ogb-mag"]
    labels = data[target].y
    splits = make_splits(labels, "ogb-mag")
    data[target].train_mask = splits["train_mask"]
    data[target].val_mask   = splits["val_mask"]
    data[target].test_mask  = splits["test_mask"]
    print(f"  OGB-MAG loaded. Target: {target} | Classes: {config.DATASET_NUM_CLASSES['ogb-mag']}")
    return {"name": "ogb-mag", "data": data, "target": target, **splits}


# main entry

LOADERS = {
    "dblp":    load_dblp,
    "acm":     load_acm,
    "imdb":    load_imdb,
    "ogb-mag": load_ogbmag,
}


def load(dataset_name: str) -> dict:
    """Load a single dataset by name. Returns the result dict."""
    if dataset_name not in LOADERS:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Choose from {list(LOADERS.keys())}")
    return LOADERS[dataset_name]()


def load_all() -> dict:
    """Load all datasets. Returns dict keyed by dataset name."""
    return {name: loader() for name, loader in LOADERS.items()}


# TESTING
if __name__ == "__main__":
    datasets_to_load = [ACTIVE_DATASET] if ACTIVE_DATASET else list(LOADERS.keys())
    print(f"ACTIVE_DATASET = {ACTIVE_DATASET}")
    print(f"Loading: {datasets_to_load}\n")

    for name in datasets_to_load:
        result = load(name)
        data   = result["data"]
        target = result["target"]

        print(f"\n  Node types    : {data.node_types}")
        print(f"  Edge types    : {data.edge_types}")
        print(f"  Target nodes  : {data[target].y.shape[0]}")
        print(f"  Train nodes   : {result['train_mask'].sum().item()}")
        print(f"  Val nodes     : {result['val_mask'].sum().item()}")
        print(f"  Test nodes    : {result['test_mask'].sum().item()}")
        print()

    print("loader.py OK")