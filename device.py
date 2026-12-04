"""
device.py — which device a run uses, chosen per command with --device.

    auto  GPU if one is available, else CPU (default; same as before)
    cuda  GPU, error if none is available
    cpu   CPU, even on a machine with a GPU

The resolved device is recorded with every run ("cpu" or "cuda"), so CPU
and GPU results never mix in the analysis.
"""

DEVICE_CHOICES = ["auto", "cuda", "cpu"]


def resolve_device(name: str | None = "auto"):
    """'auto' | 'cuda' | 'cpu' (or None = auto) -> torch.device."""
    import torch                         # lazy: keeps `main.py --help` fast
    name = name or "auto"
    if name not in DEVICE_CHOICES:
        raise ValueError(f"Unknown device '{name}', choose from {DEVICE_CHOICES}")
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but no CUDA GPU is available")
    return torch.device(name)


def is_cpu_run(row: dict) -> bool:
    """True for a result row trained/run on CPU. Rows from before the
    device column existed were all GPU runs."""
    return row.get("device") == "cpu"