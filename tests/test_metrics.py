"""
tests/test_metrics.py
Tests for evaluation/metrics.py.
"""

import torch
import pytest

from evaluation.metrics import compute_metrics


def test_returns_expected_keys():
    logits = torch.randn(100, 4)
    labels = torch.randint(0, 4, (100,))
    mask   = torch.ones(100, dtype=torch.bool)
    m = compute_metrics(logits, labels, mask)
    assert set(m.keys()) == {"accuracy", "macro_f1", "weighted_f1", "roc_auc"}


def test_perfect_prediction():
    """If logits perfectly match labels, accuracy should be 1.0."""
    labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    # build logits that argmax exactly to labels
    logits = torch.zeros(8, 4)
    for i, y in enumerate(labels):
        logits[i, y] = 10.0
    mask = torch.ones(8, dtype=torch.bool)

    m = compute_metrics(logits, labels, mask)
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["weighted_f1"] == 1.0


def test_mask_selects_subset():
    """Only masked nodes should count toward metrics."""
    labels = torch.tensor([0, 1, 2, 3])
    logits = torch.zeros(4, 4)
    for i, y in enumerate(labels):
        logits[i, y] = 10.0
    # corrupt one prediction that is masked out — shouldn't affect score
    logits[3] = torch.tensor([10.0, 0, 0, 0])  # predicts 0, true is 3

    mask = torch.tensor([True, True, True, False])  # exclude the wrong one
    m = compute_metrics(logits, labels, mask)
    assert m["accuracy"] == 1.0


def test_accuracy_in_valid_range():
    logits = torch.randn(200, 3)
    labels = torch.randint(0, 3, (200,))
    mask   = torch.ones(200, dtype=torch.bool)
    m = compute_metrics(logits, labels, mask)
    assert 0.0 <= m["accuracy"] <= 1.0
    assert 0.0 <= m["macro_f1"] <= 1.0
    assert 0.0 <= m["weighted_f1"] <= 1.0


def test_roc_auc_present_for_multiclass():
    """With all classes present, roc_auc should compute."""
    labels = torch.tensor([0, 1, 2] * 20)
    logits = torch.randn(60, 3)
    mask   = torch.ones(60, dtype=torch.bool)
    m = compute_metrics(logits, labels, mask)
    assert m["roc_auc"] is not None
    assert 0.0 <= m["roc_auc"] <= 1.0


def test_roc_auc_none_when_class_missing():
    """If a class is absent from the masked subset, roc_auc returns None."""
    # only classes 0 and 1 present, but logits have 3 columns
    labels = torch.tensor([0, 1, 0, 1])
    logits = torch.randn(4, 3)
    mask   = torch.ones(4, dtype=torch.bool)
    m = compute_metrics(logits, labels, mask)
    assert m["roc_auc"] is None


def test_partial_mask_count():
    labels = torch.randint(0, 3, (50,))
    logits = torch.randn(50, 3)
    mask   = torch.zeros(50, dtype=torch.bool)
    mask[:10] = True   # only first 10
    # should not raise, should compute on 10 nodes
    m = compute_metrics(logits, labels, mask)
    assert 0.0 <= m["accuracy"] <= 1.0