"""
experiments/ablations.py
Graph ablations — ONE modification applied in memory to a freshly loaded
HeteroData graph, before the family transform. Never saved to disk,
never combined, seeded by the run's seed.

Spec strings (CLI --ablation):
    remove_edge_type:author-paper    delete relation(s) between the two
                                     node types, BOTH directions
    shuffle_edge_type:author-paper   keep edges, randomize endpoints
                                     (removes signal, keeps density)
    sparsify:0.25                    randomly remove 25% of ALL edges
    feature_noise:0.1                add Gaussian noise (sigma) to features
    feature_zero:0.3                 zero 30% of feature values
    remove_node_type:term            drop a node type + incident edges
                                     (target type guarded)

Usage:
    spec = parse_spec("sparsify:0.25")
    apply_ablation(result, spec, seed=42)     # modifies result["data"]
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import torch

ABLATION_TYPES = {"remove_edge_type", "shuffle_edge_type", "sparsify",
                  "feature_noise", "feature_zero", "remove_node_type"}


# ── spec parsing ───────────────────────────────────────────────────────────────
def parse_spec(spec_str: str) -> dict:
    """'sparsify:0.25' -> {'type': 'sparsify', 'arg': '0.25'} (validated)."""
    if ":" not in spec_str:
        raise ValueError(f"Ablation spec needs 'type:arg', got '{spec_str}'")
    name, arg = spec_str.split(":", 1)
    if name not in ABLATION_TYPES:
        raise ValueError(f"Unknown ablation '{name}', "
                         f"choose from {sorted(ABLATION_TYPES)}")
    if name in ("sparsify", "feature_noise", "feature_zero"):
        val = float(arg)
        if name != "feature_noise" and not (0.0 < val < 1.0):
            raise ValueError(f"{name} fraction must be in (0,1), got {val}")
        if name == "feature_noise" and val <= 0:
            raise ValueError(f"feature_noise sigma must be > 0, got {val}")
    if name in ("remove_edge_type", "shuffle_edge_type") and "-" not in arg:
        raise ValueError(f"{name} needs 'srctype-dsttype', got '{arg}'")
    return {"type": name, "arg": arg}


def _matching_edge_types(data, pair: str):
    """Edge types between the two node types, both directions."""
    a, b = pair.split("-", 1)
    ets = [et for et in data.edge_types
           if (et[0] == a and et[2] == b) or (et[0] == b and et[2] == a)]
    if not ets:
        raise ValueError(f"No edge types between '{a}' and '{b}' "
                         f"(have: {list(data.edge_types)})")
    return ets


# ── the modifications ──────────────────────────────────────────────────────────
def remove_edge_type(data, pair: str, gen=None):
    for et in _matching_edge_types(data, pair):
        del data[et]


def shuffle_edge_type(data, pair: str, gen=None):
    for et in _matching_edge_types(data, pair):
        ei = data[et].edge_index
        perm = torch.randperm(ei.shape[1], generator=gen)
        data[et].edge_index = torch.stack([ei[0], ei[1][perm]])


def sparsify(data, fraction: float, gen=None):
    for et in data.edge_types:
        ei = data[et].edge_index
        n  = ei.shape[1]
        keep = torch.randperm(n, generator=gen)[: int(n * (1 - fraction))]
        data[et].edge_index = ei[:, keep.sort().values]


def feature_noise(data, sigma: float, gen=None):
    for nt in data.node_types:
        if hasattr(data[nt], "x") and data[nt].x is not None:
            noise = torch.randn(data[nt].x.shape, generator=gen) * sigma
            data[nt].x = data[nt].x + noise


def feature_zero(data, fraction: float, gen=None):
    for nt in data.node_types:
        if hasattr(data[nt], "x") and data[nt].x is not None:
            mask = torch.rand(data[nt].x.shape, generator=gen) < fraction
            data[nt].x = data[nt].x.masked_fill(mask, 0.0)


def remove_node_type(data, node_type: str, target: str = None, gen=None):
    if node_type == target:
        raise ValueError(f"Cannot remove the target node type '{target}'")
    if node_type not in data.node_types:
        raise ValueError(f"No node type '{node_type}' "
                         f"(have: {list(data.node_types)})")
    for et in list(data.edge_types):
        if et[0] == node_type or et[2] == node_type:
            del data[et]
    del data[node_type]


# ── entry point ────────────────────────────────────────────────────────────────
def apply_ablation(result: dict, spec: dict, seed: int = 42) -> dict:
    """Apply ONE ablation to result['data'] in place. Returns result."""
    data = result["data"]
    gen  = torch.Generator().manual_seed(seed)
    kind, arg = spec["type"], spec["arg"]

    if kind == "remove_edge_type":
        remove_edge_type(data, arg, gen)
    elif kind == "shuffle_edge_type":
        shuffle_edge_type(data, arg, gen)
    elif kind == "sparsify":
        sparsify(data, float(arg), gen)
    elif kind == "feature_noise":
        feature_noise(data, float(arg), gen)
    elif kind == "feature_zero":
        feature_zero(data, float(arg), gen)
    elif kind == "remove_node_type":
        remove_node_type(data, arg, target=result.get("target"), gen=gen)
    return result