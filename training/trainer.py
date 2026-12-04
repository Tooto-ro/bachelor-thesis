"""
training/trainer.py
The shared training loop for all GNN models (GCN, GraphSAGE, GAT, RGCN, HGT,
Simple-HGN).

One function, train_model(), handles the full cycle:
    - move data to device
    - set up optimizer from hyperparams
    - training loop with the LR-decay protocol (stop when LR < lr_min)
    - wrap in Profiler (energy/time/vram)
    - compute final test metrics + train_val_gap
    - save checkpoint to CHECKPOINT_DIR/{run_id}.pt
    - return a metrics dict for db.store_metrics()

The trainer does NOT create the DB run or the logger — the caller
(main.py / search.py) creates those and passes them in. The trainer just
trains one model and returns numbers.

Models are called uniformly as model(data): each model pulls what it needs
(GCN uses x/edge_index, RGCN also uses edge_type), so the trainer never
branches on model type.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import torch
import torch.nn.functional as F

import config
from profiler import Profiler
from evaluation.metrics import compute_metrics


def _move_to_device(data: dict, device) -> dict:
    """Copy of the data dict with every tensor moved to device — including
    tensors inside nested dicts (x_dict / edge_index_dict for HGT)."""
    moved = {}
    for k, v in data.items():
        if torch.is_tensor(v):
            moved[k] = v.to(device)
        elif isinstance(v, dict):
            moved[k] = {kk: (vv.to(device) if torch.is_tensor(vv) else vv)
                        for kk, vv in v.items()}
        else:
            moved[k] = v
    return moved


def _masked_logits_and_labels(out, data):
    """
    Align model output with target-node labels.

    Homogeneous/relational pipelines return logits over ALL nodes, but labels
    only exist for target nodes. target_mask selects target rows from `out`;
    the split masks (train/val/test) are already in full-node space.

    Returns (target_logits, labels, train_mask_t, val_mask_t, test_mask_t)
    where the masks are expressed relative to the target-node subset.
    """
    target_mask = data["target_mask"]
    target_logits = out[target_mask]            # [n_target, num_classes]
    labels        = data["labels"]              # [n_target]

    # split masks are full-node-space bool; restrict to target nodes
    train_mask = data["train_mask"][target_mask]
    val_mask   = data["val_mask"][target_mask]
    test_mask  = data["test_mask"][target_mask]

    return target_logits, labels, train_mask, val_mask, test_mask


def train_model(model, data: dict, hyperparams: dict,
                run_id: str, logger=None, device=None) -> dict:
    """
    Train a single GNN model and return a metrics dict.

    Args:
        model       : instantiated GNN model (nn.Module)
        data        : dict from a data pipeline (homogeneous/relational)
        hyperparams : dict with lr, weight_decay, and optionally
                      max_epochs / patience / min_epochs (else config defaults)
        run_id      : UUID string, used for the checkpoint filename
        logger      : Logger instance or None
        device      : torch.device; auto-detected if None

    Returns:
        metrics dict ready for db.store_metrics()
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data  = _move_to_device(data, device)
    model = model.to(device)

    lr           = hyperparams.get("lr", 1e-3)
    weight_decay = hyperparams.get("weight_decay", 0.0)
    max_epochs   = hyperparams.get("max_epochs", config.MAX_EPOCHS)
    min_epochs   = hyperparams.get("min_epochs", config.MIN_EPOCHS)
    # LR decay protocol (Dwivedi et al., 2022): halve LR when val loss stalls,
    # stop when LR < lr_min. `patience` here is the scheduler's patience.
    patience     = hyperparams.get("patience", config.LR_DECAY_PATIENCE)
    lr_factor    = hyperparams.get("lr_factor", config.LR_DECAY_FACTOR)
    lr_min       = hyperparams.get("lr_min", config.LR_MIN)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=lr_factor, patience=patience,
    )
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    best_val_loss     = float("inf")
    best_train_loss   = float("inf")
    convergence_epoch = max_epochs
    epochs_run        = 0
    best_state        = None
    best_val_metrics  = {}
    history           = []   # per-epoch record, returned to caller (not stored in DB)

    with Profiler(
        run_id        = run_id,
        logger        = logger,
        phase         = "training",
        num_epochs    = max_epochs,
        extra_context = {"num_params": num_params, **hyperparams},
        device        = device,
    ) as prof:
        for epoch in range(1, max_epochs + 1):
            epochs_run = epoch
            # ── train step ─────────────────────────────────────────────────────
            model.train()
            optimizer.zero_grad()
            out = model(data)
            tl, labels, train_mask, val_mask, _ = _masked_logits_and_labels(out, data)
            loss = F.cross_entropy(tl[train_mask], labels[train_mask])
            loss.backward()
            optimizer.step()

            # ── validation ─────────────────────────────────────────────────────
            model.eval()
            with torch.no_grad():
                out = model(data)
                tl, labels, _, val_mask, _ = _masked_logits_and_labels(out, data)
                val_loss = F.cross_entropy(tl[val_mask], labels[val_mask]).item()

            # ── best-epoch bookkeeping (weights restored after training) ───────
            if val_loss < best_val_loss:
                best_val_loss     = val_loss
                best_train_loss   = loss.item()
                convergence_epoch = epoch
                best_state        = {k: v.detach().cpu().clone()
                                     for k, v in model.state_dict().items()}
                # val metrics at the best epoch — used by search for selection
                best_val_metrics  = compute_metrics(tl, labels, val_mask)

            # LR decay protocol: halve LR when val loss plateaus
            scheduler.step(val_loss)
            current_lr = optimizer.param_groups[0]["lr"]

            history.append({
                "epoch":    epoch,
                "loss":     round(loss.item(), 6),
                "val_loss": round(val_loss, 6),
                "lr":       current_lr,
            })

            if logger:
                logger.log("epoch.completed", {
                    "epoch":    epoch,
                    "loss":     round(loss.item(), 4),
                    "val_loss": round(val_loss, 4),
                    "lr":       current_lr,
                })

            # stop when the LR has decayed to negligible — model has converged
            if epoch >= min_epochs and current_lr < lr_min:
                break

        # actual epochs (not max_epochs) -> correct time_per_epoch_s
        prof.epochs_run = epochs_run

    # ── restore best weights ───────────────────────────────────────────────────
    if best_state is not None:
        model.load_state_dict(best_state)

    # ── final test metrics ─────────────────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        out = model(data)
        tl, labels, _, _, test_mask = _masked_logits_and_labels(out, data)
        test_metrics = compute_metrics(tl, labels, test_mask)

    train_val_gap = round(best_train_loss - best_val_loss, 6)

    # ── save checkpoint ────────────────────────────────────────────────────────
    ckpt_dir = Path(config.CHECKPOINT_DIR)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run_id}.pt"
    torch.save(model.state_dict(), ckpt_path)

    # ── assemble metrics ───────────────────────────────────────────────────────
    # val_* keys are for SELECTION (search picks winners on validation);
    # they are not DB columns and get filtered out by the metrics allowlist.
    metrics = {
        **prof.result,
        **test_metrics,
        "convergence_epoch": convergence_epoch,
        "epochs_run":        epochs_run,
        "train_val_gap":     train_val_gap,
        "num_params":        num_params,
        "val_accuracy":      best_val_metrics.get("accuracy"),
        "val_macro_f1":      best_val_metrics.get("macro_f1"),
        "history":           history,   # filtered out by the DB allowlist
    }
    return metrics