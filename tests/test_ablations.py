"""
tests/test_ablations.py
Tests for experiments/ablations.py. Uses DBLP (cached locally); each test
loads fresh since ablations modify in place.
"""

import pytest
import torch

from datasets.loader import load
from experiments.ablations import parse_spec, apply_ablation, ABLATION_TYPES


def fresh():
    return load("dblp")


# ── spec parsing ───────────────────────────────────────────────────────────────

def test_parse_valid_specs():
    assert parse_spec("sparsify:0.25") == {"type": "sparsify", "arg": "0.25"}
    assert parse_spec("remove_edge_type:author-paper")["type"] == "remove_edge_type"


def test_parse_rejects_unknown_type():
    with pytest.raises(ValueError):
        parse_spec("explode:0.5")


def test_parse_rejects_bad_fraction():
    with pytest.raises(ValueError):
        parse_spec("sparsify:1.5")


def test_parse_rejects_missing_arg():
    with pytest.raises(ValueError):
        parse_spec("sparsify")


def test_parse_rejects_bad_pair():
    with pytest.raises(ValueError):
        parse_spec("remove_edge_type:authorpaper")


# ── remove_edge_type ───────────────────────────────────────────────────────────

def test_remove_edge_type_bidirectional():
    r = fresh()
    before = set(r["data"].edge_types)
    apply_ablation(r, parse_spec("remove_edge_type:author-paper"), seed=42)
    after = set(r["data"].edge_types)
    removed = before - after
    assert len(removed) == 2                       # both directions
    assert all({et[0], et[2]} == {"author", "paper"} for et in removed)


def test_remove_edge_type_unknown_pair_raises():
    r = fresh()
    with pytest.raises(ValueError):
        apply_ablation(r, parse_spec("remove_edge_type:author-conference"),
                       seed=42)


# ── shuffle_edge_type ──────────────────────────────────────────────────────────

def test_shuffle_keeps_counts_changes_endpoints():
    r = fresh()
    et = [e for e in r["data"].edge_types
          if {e[0], e[2]} == {"author", "paper"}][0]
    before = r["data"][et].edge_index.clone()
    apply_ablation(r, parse_spec("shuffle_edge_type:author-paper"), seed=42)
    after = r["data"][et].edge_index
    assert after.shape == before.shape             # density preserved
    assert torch.equal(after[0], before[0])        # sources untouched
    assert not torch.equal(after[1], before[1])    # destinations rewired


def test_shuffle_seeded_reproducible():
    r1, r2 = fresh(), fresh()
    spec = parse_spec("shuffle_edge_type:author-paper")
    apply_ablation(r1, spec, seed=7)
    apply_ablation(r2, spec, seed=7)
    et = [e for e in r1["data"].edge_types
          if {e[0], e[2]} == {"author", "paper"}][0]
    assert torch.equal(r1["data"][et].edge_index, r2["data"][et].edge_index)


# ── sparsify ───────────────────────────────────────────────────────────────────

def test_sparsify_removes_fraction():
    r = fresh()
    before = {et: r["data"][et].edge_index.shape[1]
              for et in r["data"].edge_types}
    apply_ablation(r, parse_spec("sparsify:0.5"), seed=42)
    for et, n in before.items():
        assert r["data"][et].edge_index.shape[1] == int(n * 0.5)


# ── feature ablations ──────────────────────────────────────────────────────────

def test_feature_noise_changes_features():
    r = fresh()
    before = r["data"]["author"].x.clone()
    apply_ablation(r, parse_spec("feature_noise:0.1"), seed=42)
    after = r["data"]["author"].x
    assert after.shape == before.shape
    assert not torch.equal(after, before)
    assert torch.isclose(after.mean(), before.mean(), atol=0.01)


def test_feature_zero_zeroes_fraction():
    r = fresh()
    apply_ablation(r, parse_spec("feature_zero:0.3"), seed=42)
    x = r["data"]["author"].x
    zero_frac = (x == 0).float().mean().item()
    assert zero_frac >= 0.29                       # at least the masked 30%


# ── remove_node_type ───────────────────────────────────────────────────────────

def test_remove_node_type_drops_type_and_edges():
    r = fresh()
    apply_ablation(r, parse_spec("remove_node_type:conference"), seed=42)
    assert "conference" not in r["data"].node_types
    assert all("conference" not in (et[0], et[2])
               for et in r["data"].edge_types)


def test_remove_target_type_guarded():
    r = fresh()                                    # DBLP target = author
    with pytest.raises(ValueError, match="target"):
        apply_ablation(r, parse_spec("remove_node_type:author"), seed=42)


def test_remove_unknown_type_raises():
    r = fresh()
    with pytest.raises(ValueError):
        apply_ablation(r, parse_spec("remove_node_type:banana"), seed=42)

# ── direction consistency (sparsify / shuffle) ────────────────────────────────

def _edge_set(ei):
    return set(map(tuple, ei.t().tolist()))


def _assert_reverse_is_mirror(data):
    """Every relation with a reverse type must be its exact mirror."""
    for (s, rel, d) in data.edge_types:
        rev = [et for et in data.edge_types if et[0] == d and et[2] == s]
        if s != d and len(rev) == 1:
            assert _edge_set(data[(s, rel, d)].edge_index) == \
                   _edge_set(data[rev[0]].edge_index.flip(0))


def test_sparsify_keeps_directions_consistent():
    r = fresh()
    apply_ablation(r, parse_spec("sparsify:0.25"), seed=42)
    _assert_reverse_is_mirror(r["data"])


def test_sparsify_only_removes():
    r, orig = fresh(), fresh()
    apply_ablation(r, parse_spec("sparsify:0.25"), seed=42)
    for et in r["data"].edge_types:
        assert _edge_set(r["data"][et].edge_index) <= \
               _edge_set(orig["data"][et].edge_index)


def test_shuffle_keeps_directions_consistent():
    r = fresh()
    apply_ablation(r, parse_spec("shuffle_edge_type:author-paper"), seed=42)
    _assert_reverse_is_mirror(r["data"])


def test_sparsify_pairs_same_type_reverse():
    """ACM-style cite/ref (paper->paper both ways) must be paired too."""
    from torch_geometric.data import HeteroData
    data = HeteroData()
    data["paper"].x = torch.randn(20, 4)
    pairs = torch.cartesian_prod(torch.arange(20), torch.arange(20))
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    pick = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(0))[:40]
    cite = pairs[pick].t().contiguous()
    data["paper", "cite", "paper"].edge_index = cite
    data["paper", "ref", "paper"].edge_index  = cite.flip(0)
    apply_ablation({"data": data, "target": "paper"},
                   parse_spec("sparsify:0.25"), seed=42)
    assert data["paper", "cite", "paper"].edge_index.shape[1] == 30
    assert _edge_set(data["paper", "ref", "paper"].edge_index) == \
           _edge_set(data["paper", "cite", "paper"].edge_index.flip(0))


# ── pairing per real dataset (guards against silent unpaired fallback) ────────

EXPECTED_PAIRS = {
    "dblp": [{"author", "paper"}, {"paper", "term"}, {"paper", "conference"}],
    "acm":  [{"paper"}, {"paper", "author"}, {"paper", "subject"},
             {"paper", "term"}],                          # {"paper"} = cite/ref
    "imdb": [{"movie", "director"}, {"movie", "actor"}, {"movie", "keyword"}],
}


@pytest.mark.parametrize("name", ["dblp", "acm", "imdb"])
def test_all_reverse_pairs_found(name):
    from experiments.ablations import _mirror_groups
    data = load(name)["data"]
    groups, _ = _mirror_groups(data, list(data.edge_types))

    assert all(rev is not None for _, rev in groups), \
        f"unpaired edge types: {[f for f, r in groups if r is None]}"
    found = sorted([{f[0], f[2]} for f, _ in groups], key=sorted)
    assert found == sorted(EXPECTED_PAIRS[name], key=sorted)


@pytest.mark.parametrize("name", ["dblp", "acm", "imdb"])
def test_sparsify_mirror_and_counts_per_dataset(name):
    from experiments.ablations import _mirror_groups
    p = 0.25
    r = load(name)
    data = r["data"]
    groups, _ = _mirror_groups(data, list(data.edge_types))
    n_before = {et: data[et].edge_index.shape[1] for et in data.edge_types}

    apply_ablation(r, parse_spec(f"sparsify:{p}"), seed=42)

    for fwd, rev in groups:
        assert data[fwd].edge_index.shape[1] == int(n_before[fwd] * (1 - p))
        assert _edge_set(data[rev].edge_index) == \
               _edge_set(data[fwd].edge_index.flip(0))