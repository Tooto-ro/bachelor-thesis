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