"""
training/kge_trainer.py
Two-phase trainer for KGE models (TransE, DistMult, ComplEx).

Phase 1 — embedding training (link prediction):
    minibatches of positive triples (90% split) vs sampled negatives,
    model-specific loss (margin ranking or BCE), LR-decay protocol.
    Validation loss uses ONE fixed set of negatives (sampled once), and the
    embeddings from the best-validation epoch are restored before phase 2.
Phase 2 — node classification:
    freeze embeddings, train a 2-layer MLP on the target nodes' embedding
    rows using the standard 60/20/20 node split — same test set as the
    GNN models, so final metrics are directly comparable.

Both phases run inside ONE profiler session: the training row's energy is
the full cost of producing the model. epochs_run counts the epochs of both
phases. The per-phase breakdown is logged as a kge.phase_breakdown event.

The checkpoint stores both parts: {"kge": ..., "mlp": ...}.

KGEClassifier wraps frozen-embeddings + MLP into a module whose
forward(data) returns logits for the TARGET nodes — inference rebuilds it
for the timed passes.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from profiler import Profiler
from evaluation.metrics import compute_metrics
from datasets.kge import sample_negatives

from models.transe import TransE
from models.distmult import DistMult
from models.complex import ComplEx

KGE_MODEL_REGISTRY = {
    "transe":   TransE,
    "distmult": DistMult,
    "complex":  ComplEx,
}


def build_kge_model(model_name: str, data: dict, hp: dict):
    cls = KGE_MODEL_REGISTRY[model_name]
    kwargs = dict(
        num_entities  = data["num_entities"],
        num_relations = data["num_relations"],
        embedding_dim = hp.get("embedding_dim", 128),
    )
    if model_name == "transe":
        kwargs["margin"] = hp.get("margin", config.KGE_MARGIN)
    return cls(**kwargs)


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int,
                 dropout: float = 0.5):
        super().__init__()
        self.fc1     = nn.Linear(in_dim, hidden_dim)
        self.fc2     = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.fc2(x)


class KGEClassifier(nn.Module):
    """Frozen entity embeddings + MLP head; forward(data) -> target logits.
    Used by inference for the timed passes (mirrors GNN model(data))."""

    def __init__(self, kge_model: nn.Module, mlp: MLP,
                 target_offset: int, n_target: int):
        super().__init__()
        self.kge  = kge_model
        self.mlp  = mlp
        self.target_offset = target_offset
        self.n_target      = n_target

    def forward(self, data=None):
        ids = torch.arange(self.target_offset,
                           self.target_offset + self.n_target,
                           device=self.mlp.fc1.weight.device)
        emb = self.kge.entity_embedding(ids)
        return self.mlp(emb)


def _lr_of(optimizer):
    return optimizer.param_groups[0]["lr"]


def train_kge_model(model, data: dict, hyperparams: dict,
                    run_id: str, logger=None, device=None) -> dict:
    """
    Run both phases; returns a metrics dict shaped like the GNN trainer's
    (accuracy/f1/val_* for selection, profiler resources, history, ...).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    train_triples = data["train_triples"].to(device)
    val_triples   = data["val_triples"].to(device)
    labels        = data["labels"].to(device)
    train_mask    = data["train_mask"].to(device)
    val_mask      = data["val_mask"].to(device)
    test_mask     = data["test_mask"].to(device)

    lr          = hyperparams.get("lr", 1e-3)
    max_epochs  = hyperparams.get("max_epochs", config.MAX_EPOCHS)
    min_epochs  = hyperparams.get("min_epochs", config.MIN_EPOCHS)
    patience    = hyperparams.get("patience", config.LR_DECAY_PATIENCE)
    lr_factor   = hyperparams.get("lr_factor", config.LR_DECAY_FACTOR)
    lr_min      = hyperparams.get("lr_min", config.LR_MIN)
    batch_size  = hyperparams.get("batch_size", config.KGE_BATCH_SIZE)
    neg_per_pos = hyperparams.get("neg_per_pos", config.KGE_NEG_PER_POS)

    mlp_lr      = hyperparams.get("mlp_lr", 1e-3)
    mlp_hidden  = hyperparams.get("mlp_hidden", 64)
    mlp_dropout = hyperparams.get("mlp_dropout", 0.5)

    num_params_kge = sum(p.numel() for p in model.parameters())
    history = []

    with Profiler(
        run_id        = run_id,
        logger        = logger,
        phase         = "training",
        num_epochs    = max_epochs,
        extra_context = {"family": "kge", **hyperparams},
        device        = device,
    ) as prof:

        # ══ PHASE 1 — embedding training ══════════════════════════════════════
        t_phase1 = time.perf_counter()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=lr_factor, patience=patience)

        n_train = train_triples.shape[0]
        phase1_epochs = 0

        # fixed validation negatives: the val loss must be comparable across
        # epochs, both for the LR scheduler and for picking the best epoch
        val_neg = sample_negatives(val_triples, data["num_entities"],
                                   seed=0).to(device)
        best_p1_loss, best_p1_epoch, best_p1_state = float("inf"), 0, None

        for epoch in range(1, max_epochs + 1):
            model.train()
            perm = torch.randperm(n_train, device=device)
            epoch_loss, n_batches = 0.0, 0

            for start in range(0, n_train, batch_size):
                pos = train_triples[perm[start:start + batch_size]]
                neg = sample_negatives(
                    pos.repeat(neg_per_pos, 1), data["num_entities"])
                loss = model.loss(pos, neg.to(device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches  += 1

            # validation loss on the 5% val triples
            model.eval()
            with torch.no_grad():
                val_loss = model.loss(val_triples, val_neg).item()

            if val_loss < best_p1_loss:
                best_p1_loss, best_p1_epoch = val_loss, epoch
                best_p1_state = {k: v.detach().clone()
                                 for k, v in model.state_dict().items()}

            scheduler.step(val_loss)
            current_lr = _lr_of(optimizer)
            history.append({"phase": 1, "epoch": epoch,
                            "loss": round(epoch_loss / n_batches, 6),
                            "val_loss": round(val_loss, 6),
                            "lr": current_lr})
            phase1_epochs = epoch
            if epoch >= min_epochs and current_lr < lr_min:
                break

        # restore the best-validation embeddings (not the last epoch's)
        if best_p1_state is not None:
            model.load_state_dict(best_p1_state)

        phase1_time = time.perf_counter() - t_phase1

        # ══ PHASE 2 — MLP classifier on frozen embeddings ═════════════════════
        t_phase2 = time.perf_counter()
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()

        target_ids = torch.arange(
            data["target_offset"],
            data["target_offset"] + data["n_target"], device=device)
        with torch.no_grad():
            emb = model.entity_embedding(target_ids)   # [n_target, dim(x2)]

        mlp = MLP(emb.shape[1], mlp_hidden,
                  data["num_classes"], mlp_dropout).to(device)
        optimizer2 = torch.optim.Adam(mlp.parameters(), lr=mlp_lr)
        scheduler2 = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer2, mode="min", factor=lr_factor, patience=patience)

        best_val_loss, best_train_loss = float("inf"), float("inf")
        convergence_epoch, best_state, best_val_metrics = max_epochs, None, {}
        phase2_epochs = 0

        for epoch in range(1, max_epochs + 1):
            phase2_epochs = epoch
            mlp.train()
            optimizer2.zero_grad()
            out  = mlp(emb)
            loss = F.cross_entropy(out[train_mask], labels[train_mask])
            loss.backward()
            optimizer2.step()

            mlp.eval()
            with torch.no_grad():
                out      = mlp(emb)
                val_loss = F.cross_entropy(out[val_mask],
                                           labels[val_mask]).item()

            if val_loss < best_val_loss:
                best_val_loss     = val_loss
                best_train_loss   = loss.item()
                convergence_epoch = epoch
                best_state        = {k: v.detach().cpu().clone()
                                     for k, v in mlp.state_dict().items()}
                best_val_metrics  = compute_metrics(out, labels, val_mask)

            scheduler2.step(val_loss)
            current_lr = _lr_of(optimizer2)
            history.append({"phase": 2, "epoch": epoch,
                            "loss": round(loss.item(), 6),
                            "val_loss": round(val_loss, 6),
                            "lr": current_lr})
            if epoch >= min_epochs and current_lr < lr_min:
                break

        phase2_time = time.perf_counter() - t_phase2

        # actual epochs of both phases -> correct time_per_epoch_s
        epochs_run = phase1_epochs + phase2_epochs
        prof.epochs_run = epochs_run

    if best_state is not None:
        mlp.load_state_dict(best_state)

    # ── test metrics ───────────────────────────────────────────────────────────
    mlp.eval()
    with torch.no_grad():
        out          = mlp(emb)
        test_metrics = compute_metrics(out, labels, test_mask)

    num_params = num_params_kge + sum(p.numel() for p in mlp.parameters())

    if logger:
        logger.log("kge.phase_breakdown", {
            "phase1_time_s":     round(phase1_time, 4),
            "phase1_epochs":     phase1_epochs,
            "phase1_best_epoch": best_p1_epoch,
            "phase2_time_s":     round(phase2_time, 4),
            "phase2_epochs":     phase2_epochs,
        })

    # ── checkpoint (both parts) ────────────────────────────────────────────────
    ckpt_dir = Path(config.CHECKPOINT_DIR)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"kge": model.state_dict(), "mlp": mlp.state_dict()},
               ckpt_dir / f"{run_id}.pt")

    return {
        **prof.result,
        **test_metrics,
        "convergence_epoch": convergence_epoch,           # phase-2
        "epochs_run":        epochs_run,                  # phase 1 + phase 2
        "phase1_epochs":     phase1_epochs,               # not DB columns:
        "phase1_best_epoch": best_p1_epoch,               # filtered out by
        "phase2_epochs":     phase2_epochs,               # the allowlist
        "train_val_gap":     round(best_train_loss - best_val_loss, 6),
        "num_params":        num_params,
        "val_accuracy":      best_val_metrics.get("accuracy"),
        "val_macro_f1":      best_val_metrics.get("macro_f1"),
        "history":           history,
    }