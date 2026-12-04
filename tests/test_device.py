"""
tests/test_device.py
The --device choice: auto / cuda / cpu, and how runs are told apart.
"""

import pytest
import torch

from device import resolve_device, is_cpu_run, DEVICE_CHOICES


def test_choices():
    assert DEVICE_CHOICES == ["auto", "cuda", "cpu"]


def test_cpu_always_cpu():
    assert resolve_device("cpu").type == "cpu"


def test_auto_follows_availability(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto").type == "cpu"
    assert resolve_device(None).type == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto").type == "cuda"


def test_cuda_without_gpu_raises(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="no CUDA GPU"):
        resolve_device("cuda")


def test_unknown_device_raises():
    with pytest.raises(ValueError):
        resolve_device("tpu")


def test_is_cpu_run():
    assert is_cpu_run({"device": "cpu"})
    assert not is_cpu_run({"device": "cuda"})
    assert not is_cpu_run({})                 # rows from before the column