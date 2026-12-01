"""
tests/test_trainer.py
Tests for training/trainer.py.

Uses a small synthetic graph so tests run fast and need no dataset,
Postgres, or MinIO. Verifies the training loop runs, returns the right
metrics, saves a checkpoint, and actually learns.
"""

from pathlib import Path

import torch
import pytest

import config
from models.gcn import GCN
from training.trainer import train_model


def make_learnable_data(n_nodes=200, in_dim=16, num_classes=3, seed=0):
    """
    Build a small synthetic node-classification problem where features
    are class-separable, so a GCN can actually learn something.

    Layout mimics the real pipelines: logits over all nodes, target_mask
    selects target nodes, split masks are full-node-space.
    """
    g = torch.Generator().manual_seed(seed)

    # class-separable features: each class centered at a different point
    labels = torch.randint(0, num_classes, (n_nodes,), generator=g)
    centers = torch.randn(num_classes, in_dim, generator=g) * 5
    x = centers[labels] + torch.randn(n_nodes, in_dim, generator=g)

    # homophilous edges: connect nodes to others of the SAME class, so
    # message passing reinforces the class signal (as GCN assumes).
    src_list, dst_list = [], []
    for c in range(num_classes):
        members = (labels == c).nonzero(as_tuple=True)[0]
        if len(members) < 2:
            continue
        # each member connects to a few random same-class members
        for _ in range(4):
            perm_a = members[torch.randperm(len(members), generator=g)]
            perm_b = members[torch.randperm(len(members), generator=g)]
            src_list.append(perm_a)
            dst_list.append(perm_b)
    edge_index = torch.stack([torch.cat(src_list), torch.cat(dst_list)])

    # all nodes are target nodes here
    target_mask = torch.ones(n_nodes, dtype=torch.bool)

    # 60/20/20 split
    perm = torch.randperm(n_nodes, generator=g)
    n_train = int(n_nodes * 0.6)
    n_val   = int(n_nodes * 0.2)
    train_mask = torch.zeros(n_nodes, dtype=torch.bool)
    val_mask   = torch.zeros(n_nodes, dtype=torch.bool)
    test_mask  = torch.zeros(n_nodes, dtype=torch.bool)
    train_mask[perm[:n_train]] = True
    val_mask[perm[n_train:n_train + n_val]] = True
    test_mask[perm[n_train + n_val:]] = True

    return {
        "x":           x,
        "edge_index":  edge_index,
        "labels":      labels,
        "target_mask": target_mask,
        "train_mask":  train_mask,
        "val_mask":    val_mask,
        "test_mask":   test_mask,
        "num_classes": num_classes,
        "d_max":       in_dim,
    }


@pytest.fixture
def cleanup_checkpoints(monkeypatch, tmp_path):
    """Checkpoints go to a temporary folder, never the real one."""
    monkeypatch.setattr(config, "CHECKPOINT_DIR", str(tmp_path))
    yield []


def test_returns_metrics_dict(cleanup_checkpoints):
    data  = make_learnable_data()
    model = GCN(in_dim=data["d_max"], hidden_dim=16,
                out_dim=data["num_classes"], num_layers=2)
    run_id = "test-trainer-1"
    cleanup_checkpoints.append(run_id)

    metrics = train_model(
        model, data,
        hyperparams={"lr": 0.01, "max_epochs": 30, "patience": 10},
        run_id=run_id, logger=None,
    )
    assert isinstance(metrics, dict)


def test_metrics_have_expected_keys(cleanup_checkpoints):
    data  = make_learnable_data()
    model = GCN(in_dim=data["d_max"], hidden_dim=16, out_dim=data["num_classes"])
    run_id = "test-trainer-2"
    cleanup_checkpoints.append(run_id)

    metrics = train_model(
        model, data,
        hyperparams={"lr": 0.01, "max_epochs": 30},
        run_id=run_id,
    )
    for key in ["accuracy", "macro_f1", "weighted_f1",
                "convergence_epoch", "epochs_run", "train_val_gap",
                "num_params",
                "wall_time_s", "energy_wh",
                "val_accuracy", "val_macro_f1"]:
        assert key in metrics, f"missing {key}"


def test_val_metrics_populated(cleanup_checkpoints):
    """val metrics are what search selects on — they must be real numbers."""
    data  = make_learnable_data()
    model = GCN(in_dim=data["d_max"], hidden_dim=16, out_dim=data["num_classes"])
    run_id = "test-trainer-8"
    cleanup_checkpoints.append(run_id)

    metrics = train_model(
        model, data,
        hyperparams={"lr": 0.01, "max_epochs": 30},
        run_id=run_id,
    )
    assert metrics["val_accuracy"] is not None
    assert 0.0 <= metrics["val_accuracy"] <= 1.0
    assert metrics["val_macro_f1"] is not None
    assert 0.0 <= metrics["val_macro_f1"] <= 1.0


def test_model_learns(cleanup_checkpoints):
    """On separable data, accuracy should be clearly above chance (0.33)."""
    data  = make_learnable_data(num_classes=3)
    model = GCN(in_dim=data["d_max"], hidden_dim=32,
                out_dim=data["num_classes"], num_layers=2)
    run_id = "test-trainer-3"
    cleanup_checkpoints.append(run_id)

    metrics = train_model(
        model, data,
        hyperparams={"lr": 0.01, "max_epochs": 100, "patience": 20},
        run_id=run_id,
    )
    assert metrics["accuracy"] > 0.6, \
        f"expected learning, got acc={metrics['accuracy']}"


def test_checkpoint_saved(cleanup_checkpoints):
    data  = make_learnable_data()
    model = GCN(in_dim=data["d_max"], hidden_dim=16, out_dim=data["num_classes"])
    run_id = "test-trainer-4"
    cleanup_checkpoints.append(run_id)

    train_model(model, data,
                hyperparams={"lr": 0.01, "max_epochs": 20},
                run_id=run_id)

    ckpt = Path(config.CHECKPOINT_DIR) / f"{run_id}.pt"
    assert ckpt.exists()


def test_checkpoint_is_loadable(cleanup_checkpoints):
    data  = make_learnable_data()
    model = GCN(in_dim=data["d_max"], hidden_dim=16, out_dim=data["num_classes"])
    run_id = "test-trainer-5"
    cleanup_checkpoints.append(run_id)

    train_model(model, data,
                hyperparams={"lr": 0.01, "max_epochs": 20},
                run_id=run_id)

    ckpt = Path(config.CHECKPOINT_DIR) / f"{run_id}.pt"
    state = torch.load(ckpt, weights_only=False)
    # should load into a fresh model of the same shape
    fresh = GCN(in_dim=data["d_max"], hidden_dim=16, out_dim=data["num_classes"])
    fresh.load_state_dict(state)


def test_convergence_epoch_within_range(cleanup_checkpoints):
    data  = make_learnable_data()
    model = GCN(in_dim=data["d_max"], hidden_dim=16, out_dim=data["num_classes"])
    run_id = "test-trainer-6"
    cleanup_checkpoints.append(run_id)

    MAX = 50
    metrics = train_model(
        model, data,
        hyperparams={"lr": 0.01, "max_epochs": MAX, "patience": 10},
        run_id=run_id,
    )
    assert 1 <= metrics["convergence_epoch"] <= MAX


def test_logger_receives_events(cleanup_checkpoints):
    class MockLogger:
        def __init__(self): self.events = []
        def log(self, et, payload=None): self.events.append(et)
        def flush(self): pass
        def close(self): pass

    data  = make_learnable_data()
    model = GCN(in_dim=data["d_max"], hidden_dim=16, out_dim=data["num_classes"])
    run_id = "test-trainer-7"
    cleanup_checkpoints.append(run_id)
    logger = MockLogger()

    train_model(model, data,
                hyperparams={"lr": 0.01, "max_epochs": 20},
                run_id=run_id, logger=logger)

    assert "training.started" in logger.events
    assert "training.completed" in logger.events
    assert "epoch.completed" in logger.events

def test_epochs_run_and_time_per_epoch(cleanup_checkpoints):
    """The LR-decay rule stops early; time_per_epoch must use the epochs
    actually run, not max_epochs."""
    data  = make_learnable_data()
    model = GCN(in_dim=data["d_max"], hidden_dim=16, out_dim=data["num_classes"])
    MAX = 200
    # lr_min above the start LR: the stop rule fires as soon as min_epochs
    # is reached, so exactly 3 epochs run (deterministic)
    metrics = train_model(
        model, data,
        hyperparams={"lr": 0.01, "max_epochs": MAX, "min_epochs": 3,
                     "lr_min": 0.02},
        run_id="test-trainer-epochs",
    )
    assert metrics["epochs_run"] == 3
    assert metrics["convergence_epoch"] <= metrics["epochs_run"]
    assert metrics["time_per_epoch_s"] == pytest.approx(
        metrics["wall_time_s"] / metrics["epochs_run"], rel=1e-2)
    assert len(metrics["history"]) == metrics["epochs_run"]