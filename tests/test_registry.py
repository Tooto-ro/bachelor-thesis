"""
tests/test_registry.py
Integration guards: the two MODEL_REGISTRYs must stay in sync, and
model-specific search extras must reach the model constructors.
"""

import torch

import config

N_NODES, IN_DIM, N_CLASSES = 20, 8, 4


def test_registries_in_sync():
    """search.py and inference.py must implement the same models."""
    from training.search import MODEL_REGISTRY as train_reg
    from evaluation.inference import MODEL_REGISTRY as inf_reg
    assert train_reg.keys() == inf_reg.keys()


def test_registry_models_are_known():
    """Every registered model must be a declared model in config."""
    from training.search import MODEL_REGISTRY
    assert set(MODEL_REGISTRY).issubset(set(config.MODELS))


def test_gat_extras_in_config():
    assert "heads" in config.MODEL_SEARCH_EXTRAS.get("gat", {})


def test_build_model_passes_extras():
    """_build_model must forward extras from hp to the constructor."""
    from training.search import _build_model
    data = {
        "x":           torch.randn(N_NODES, IN_DIM),
        "edge_index":  torch.randint(0, N_NODES, (2, 60)),
        "d_max":       IN_DIM,
        "num_classes": N_CLASSES,
    }
    model = _build_model("gat", data, {"hidden_dim": 16, "heads": 8})
    assert model.convs[0].heads == 8