"""
tests/test_kge_trainer.py
Tests for training/kge_trainer.py — the two-phase pipeline, on a small
synthetic triple set (no dataset/DB/MinIO needed).

The synthetic graph is class-structured: entities of the same class are
densely linked, so phase-1 embeddings cluster by class and the phase-2
MLP can beat chance.
"""

from pathlib import Path

import torch
import pytest

import config
from training.kge_trainer import (train_kge_model, build_kge_model,
                                  KGE_MODEL_REGISTRY, KGEClassifier, MLP)

N_ENT, N_REL, N_TARGET, OFFSET, N_CLASSES = 60, 2, 40, 10, 2
HP = {"lr": 0.01, "embedding_dim": 16, "mlp_lr": 0.01, "mlp_hidden": 16,
      "mlp_dropout": 0.3, "max_epochs": 40, "patience": 5, "min_epochs": 2,
      "batch_size": 64}


def make_kge_data(seed=0):
    """Class-structured triples: same-class targets link to each other."""
    g = torch.Generator().manual_seed(seed)
    labels = torch.cat([torch.zeros(N_TARGET // 2, dtype=torch.long),
                        torch.ones(N_TARGET - N_TARGET // 2, dtype=torch.long)])

    src_list, dst_list = [], []
    for c in range(N_CLASSES):
        members = OFFSET + (labels == c).nonzero(as_tuple=True)[0]
        for _ in range(10):
            src_list.append(members[torch.randperm(len(members), generator=g)])
            dst_list.append(members[torch.randperm(len(members), generator=g)])
    h = torch.cat(src_list)
    t = torch.cat(dst_list)
    r = torch.randint(0, N_REL, (len(h),), generator=g)
    triples = torch.stack([h, r, t], dim=1)

    perm = torch.randperm(len(triples), generator=g)
    triples = triples[perm]
    n_tr, n_v = int(len(triples) * 0.9), int(len(triples) * 0.05)

    idx = torch.randperm(N_TARGET, generator=g)
    train_mask = torch.zeros(N_TARGET, dtype=torch.bool)
    val_mask   = torch.zeros(N_TARGET, dtype=torch.bool)
    test_mask  = torch.zeros(N_TARGET, dtype=torch.bool)
    train_mask[idx[:24]] = True
    val_mask[idx[24:32]] = True
    test_mask[idx[32:]]  = True

    return {
        "train_triples": triples[:n_tr],
        "val_triples":   triples[n_tr:n_tr + n_v],
        "test_triples":  triples[n_tr + n_v:],
        "num_entities":  N_ENT,
        "num_relations": N_REL,
        "labels":        labels,
        "target_offset": OFFSET,
        "n_target":      N_TARGET,
        "train_mask":    train_mask,
        "val_mask":      val_mask,
        "test_mask":     test_mask,
        "num_classes":   N_CLASSES,
    }


@pytest.fixture
def cleanup_checkpoints(monkeypatch, tmp_path):
    """Checkpoints go to a temporary folder, never the real one."""
    monkeypatch.setattr(config, "CHECKPOINT_DIR", str(tmp_path))
    yield []


@pytest.mark.parametrize("model_name", list(KGE_MODEL_REGISTRY))
def test_pipeline_runs_all_models(model_name, cleanup_checkpoints):
    """Both phases complete and return the expected metric keys."""
    torch.manual_seed(0)
    data  = make_kge_data()
    model = build_kge_model(model_name, data, HP)
    run_id = f"test-kge-{model_name}"
    cleanup_checkpoints.append(run_id)

    metrics = train_kge_model(model, data, HP, run_id=run_id)

    for key in ["accuracy", "macro_f1", "val_macro_f1", "convergence_epoch",
                "epochs_run", "train_val_gap", "num_params", "wall_time_s",
                "energy_wh", "history"]:
        assert key in metrics, f"missing {key}"
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_history_covers_both_phases(cleanup_checkpoints):
    torch.manual_seed(0)
    data  = make_kge_data()
    model = build_kge_model("transe", data, HP)
    run_id = "test-kge-history"
    cleanup_checkpoints.append(run_id)

    metrics = train_kge_model(model, data, HP, run_id=run_id)
    phases = {h["phase"] for h in metrics["history"]}
    assert phases == {1, 2}


def test_checkpoint_contains_both_parts(cleanup_checkpoints):
    torch.manual_seed(0)
    data  = make_kge_data()
    model = build_kge_model("transe", data, HP)
    run_id = "test-kge-ckpt"
    cleanup_checkpoints.append(run_id)

    train_kge_model(model, data, HP, run_id=run_id)
    state = torch.load(Path(config.CHECKPOINT_DIR) / f"{run_id}.pt",
                       weights_only=False)
    assert set(state.keys()) == {"kge", "mlp"}


def test_checkpoint_rebuildable_as_classifier(cleanup_checkpoints):
    """The inference rebuild path: kge + MLP -> KGEClassifier forward."""
    torch.manual_seed(0)
    data  = make_kge_data()
    model = build_kge_model("complex", data, HP)   # complex: dim doubles
    run_id = "test-kge-rebuild"
    cleanup_checkpoints.append(run_id)

    train_kge_model(model, data, HP, run_id=run_id)
    state = torch.load(Path(config.CHECKPOINT_DIR) / f"{run_id}.pt",
                       weights_only=False)

    kge = build_kge_model("complex", data, HP)
    kge.load_state_dict(state["kge"])
    emb_dim = kge.entity_embedding.weight.shape[1]
    mlp = MLP(emb_dim, HP["mlp_hidden"], data["num_classes"],
              HP["mlp_dropout"])
    mlp.load_state_dict(state["mlp"])
    clf = KGEClassifier(kge, mlp, data["target_offset"], data["n_target"])
    clf.eval()

    out = clf(None)                     # forward needs no data
    assert out.shape == (N_TARGET, N_CLASSES)


def test_embeddings_learn_class_structure(cleanup_checkpoints):
    """On class-pure triples the pipeline must beat chance (0.5)."""
    torch.manual_seed(0)
    data  = make_kge_data()
    model = build_kge_model("transe", data, HP)
    run_id = "test-kge-learns"
    cleanup_checkpoints.append(run_id)

    metrics = train_kge_model(model, data, HP, run_id=run_id)
    assert metrics["accuracy"] >= 0.55, \
        f"expected better than chance, got {metrics['accuracy']}"


def test_num_params_counts_both_parts(cleanup_checkpoints):
    torch.manual_seed(0)
    data  = make_kge_data()
    model = build_kge_model("transe", data, HP)
    n_kge = sum(p.numel() for p in model.parameters())
    run_id = "test-kge-params"
    cleanup_checkpoints.append(run_id)

    metrics = train_kge_model(model, data, HP, run_id=run_id)
    assert metrics["num_params"] > n_kge     # kge + mlp

def test_epochs_run_covers_both_phases(cleanup_checkpoints):
    torch.manual_seed(0)
    data  = make_kge_data()
    model = build_kge_model("transe", data, HP)
    m = train_kge_model(model, data, HP, run_id="test-kge-epochs")

    assert m["epochs_run"] == m["phase1_epochs"] + m["phase2_epochs"]
    assert m["epochs_run"] == len(m["history"])
    assert m["time_per_epoch_s"] == pytest.approx(
        m["wall_time_s"] / m["epochs_run"], rel=1e-2)


def test_phase1_best_epoch_is_lowest_val_loss(cleanup_checkpoints):
    """Phase 1 must keep the embeddings of its best-validation epoch."""
    torch.manual_seed(0)
    data  = make_kge_data()
    model = build_kge_model("distmult", data, HP)
    m = train_kge_model(model, data, HP, run_id="test-kge-best")

    p1 = [h for h in m["history"] if h["phase"] == 1]
    best = min(p1, key=lambda h: h["val_loss"])
    assert m["phase1_best_epoch"] == best["epoch"]


def test_phase1_restores_best_embeddings(cleanup_checkpoints, monkeypatch):
    """The checkpointed embeddings must be the best-epoch snapshot, not the
    last epoch's (checked by recording the state at every epoch)."""
    import training.kge_trainer as kt

    torch.manual_seed(0)
    data  = make_kge_data()
    model = build_kge_model("transe", data, HP)

    snapshots = {}
    original_loss = type(model).loss

    def recording_loss(self, pos, neg):
        # called in eval mode once per epoch for validation
        if not self.training:
            snapshots[len(snapshots) + 1] = \
                self.entity_embedding.weight.detach().clone()
        return original_loss(self, pos, neg)

    monkeypatch.setattr(type(model), "loss", recording_loss)
    m = kt.train_kge_model(model, data, HP, run_id="test-kge-restore")

    state = torch.load(Path(config.CHECKPOINT_DIR) / "test-kge-restore.pt",
                       map_location="cpu", weights_only=False)
    saved = state["kge"]["entity_embedding.weight"]
    assert torch.equal(saved, snapshots[m["phase1_best_epoch"]].cpu())