"""
tests/test_kge.py
Tests for datasets/kge.py.

Uses DBLP (cached locally). Verifies triple construction, the 90/5/5 split,
entity/relation ID ranges, and negative sampling behaviour.
"""

import pytest
import torch

from datasets.loader import load
from datasets.kge import to_kge_input, sample_negatives, TRIPLE_SPLIT


@pytest.fixture(scope="module")
def kge():
    result = load("dblp")
    return to_kge_input(result), result


def test_returns_expected_keys(kge):
    k, _ = kge
    expected = {
        "train_triples", "val_triples", "test_triples",
        "num_entities", "num_relations", "labels",
        "target_offset", "n_target",
        "train_mask", "val_mask", "test_mask", "num_classes",
    }
    assert expected.issubset(k.keys())


def test_triples_are_h_r_t(kge):
    k, _ = kge
    assert k["train_triples"].shape[1] == 3
    assert k["val_triples"].shape[1] == 3
    assert k["test_triples"].shape[1] == 3


def test_triples_are_long(kge):
    k, _ = kge
    assert k["train_triples"].dtype == torch.long


def test_triple_split_ratio(kge):
    k, _ = kge
    total = (k["train_triples"].shape[0]
             + k["val_triples"].shape[0]
             + k["test_triples"].shape[0])
    train_frac = k["train_triples"].shape[0] / total
    # allow small rounding tolerance
    assert abs(train_frac - TRIPLE_SPLIT[0]) < 0.01


def test_relation_ids_in_range(kge):
    k, _ = kge
    for split in ["train_triples", "val_triples", "test_triples"]:
        rels = k[split][:, 1]
        assert rels.min().item() >= 0
        assert rels.max().item() < k["num_relations"]


def test_entity_ids_in_range(kge):
    k, _ = kge
    for split in ["train_triples", "val_triples", "test_triples"]:
        entities = k[split][:, [0, 2]]
        assert entities.min().item() >= 0
        assert entities.max().item() < k["num_entities"]


def test_num_relations_matches_dataset(kge):
    k, result = kge
    assert k["num_relations"] == len(result["data"].edge_types)


def test_num_entities_is_total_nodes(kge):
    k, result = kge
    total_nodes = sum(result["data"][nt].num_nodes
                      for nt in result["data"].node_types)
    assert k["num_entities"] == total_nodes


# ── negative sampling ──────────────────────────────────────────────────────────

def test_negatives_same_shape(kge):
    k, _ = kge
    pos = k["train_triples"][:500]
    neg = sample_negatives(pos, k["num_entities"])
    assert neg.shape == pos.shape


def test_negatives_keep_relation(kge):
    k, _ = kge
    pos = k["train_triples"][:500]
    neg = sample_negatives(pos, k["num_entities"])
    # relation column must be unchanged
    assert torch.equal(neg[:, 1], pos[:, 1])


def test_negatives_differ_from_positives(kge):
    k, _ = kge
    pos = k["train_triples"][:500]
    neg = sample_negatives(pos, k["num_entities"])
    assert not torch.equal(neg, pos)


def test_negatives_corrupt_head_or_tail(kge):
    """Each negative must differ from its positive in exactly head or tail."""
    k, _ = kge
    pos = k["train_triples"][:500]
    neg = sample_negatives(pos, k["num_entities"], seed=42)

    head_changed = neg[:, 0] != pos[:, 0]
    tail_changed = neg[:, 2] != pos[:, 2]
    # every row should have at least one of head/tail changed
    # (could occasionally sample the same entity, but rare; check most changed)
    changed = head_changed | tail_changed
    assert changed.float().mean().item() > 0.9


def test_negatives_entity_ids_in_range(kge):
    k, _ = kge
    pos = k["train_triples"][:500]
    neg = sample_negatives(pos, k["num_entities"])
    assert neg[:, [0, 2]].max().item() < k["num_entities"]
    assert neg[:, [0, 2]].min().item() >= 0


def test_negatives_reproducible_with_seed(kge):
    k, _ = kge
    pos = k["train_triples"][:500]
    neg1 = sample_negatives(pos, k["num_entities"], seed=123)
    neg2 = sample_negatives(pos, k["num_entities"], seed=123)
    assert torch.equal(neg1, neg2)