"""
evaluation/metrics.py
Classification metrics shared by the trainer and inference.

Extracted from the benchmark scripts so there is a single implementation.

Usage:
    from evaluation.metrics import compute_metrics

    metrics = compute_metrics(logits, labels, mask)
    # -> {"accuracy", "macro_f1", "weighted_f1", "roc_auc"}
"""

import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score


def compute_metrics(logits: torch.Tensor,
                    labels: torch.Tensor,
                    mask: torch.Tensor) -> dict:
    """
    Compute classification metrics for the masked nodes.

    Args:
        logits: [N, num_classes] raw model output (before softmax)
        labels: [N] integer class labels
        mask:   [N] boolean mask selecting which nodes to evaluate

    Returns:
        dict with accuracy, macro_f1, weighted_f1, roc_auc
        roc_auc is None if it cannot be computed (e.g. a class missing
        from the masked subset).
    """
    y_true = labels[mask].cpu().numpy()
    y_pred = logits[mask].argmax(dim=1).cpu().numpy()
    y_prob = F.softmax(logits[mask], dim=1).detach().cpu().numpy()

    acc         = float((y_pred == y_true).mean())
    macro_f1    = f1_score(y_true, y_pred, average="macro",    zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    try:
        roc_auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
        roc_auc = round(float(roc_auc), 6)
    except Exception:
        # happens when a class is absent from the masked subset
        roc_auc = None

    return {
        "accuracy":    round(acc, 6),
        "macro_f1":    round(float(macro_f1), 6),
        "weighted_f1": round(float(weighted_f1), 6),
        "roc_auc":     roc_auc,
    }