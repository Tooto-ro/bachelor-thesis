"""
tests/test_profiler.py
Tests for profiler.py.

NVML is mocked with a fake module, so the energy logic (counter, sampled
fallback, failed samples, GPU selection) is tested without a GPU. One extra
test runs the real profiler and is skipped when no CUDA GPU is present.
"""

import time
from types import SimpleNamespace

import pytest
import torch

import profiler
from profiler import Profiler


class MockLogger:
    def __init__(self):
        self.events = []

    def log(self, event_type, payload=None):
        self.events.append((event_type, payload or {}))

    def flush(self):
        pass

    def close(self):
        pass


class FakeNVML:
    """Minimal stand-in for pynvml.

    devices        : {uuid: {"energy": [mJ readings...] or None,
                             "power":  [mW readings or Exception...]}}
    index0         : uuid returned for nvmlDeviceGetHandleByIndex(0)
    """

    def __init__(self, devices, index0=None):
        self.devices = devices
        self.index0  = index0 or next(iter(devices))
        self._energy_calls = {u: 0 for u in devices}
        self._power_calls  = {u: 0 for u in devices}
        self.shutdown_called = False

    def nvmlDeviceGetHandleByUUID(self, uuid_bytes):
        uuid = uuid_bytes.decode()
        if uuid not in self.devices:
            raise RuntimeError("unknown uuid")
        return uuid

    def nvmlDeviceGetHandleByIndex(self, index):
        return self.index0

    def nvmlDeviceGetTotalEnergyConsumption(self, handle):
        readings = self.devices[handle].get("energy")
        if readings is None:
            raise RuntimeError("NVML_ERROR_NOT_SUPPORTED")
        i = min(self._energy_calls[handle], len(readings) - 1)
        self._energy_calls[handle] += 1
        return readings[i]

    def nvmlDeviceGetPowerUsage(self, handle):
        seq = self.devices[handle].get("power", [100_000])
        value = seq[self._power_calls[handle] % len(seq)]
        self._power_calls[handle] += 1
        if isinstance(value, Exception):
            raise value
        return value

    def nvmlDeviceGetUtilizationRates(self, handle):
        return SimpleNamespace(gpu=50)

    def nvmlShutdown(self):
        self.shutdown_called = True


@pytest.fixture(autouse=True)
def no_real_nvml(monkeypatch):
    """Default: no NVML (deterministic). Tests opt in to a fake one."""
    monkeypatch.setattr(profiler, "_nvml", lambda: None)
    monkeypatch.setattr(profiler, "_torch_gpu_uuid", lambda: None)


def use_fake(monkeypatch, fake, torch_uuid=None):
    monkeypatch.setattr(profiler, "_nvml", lambda: fake)
    monkeypatch.setattr(profiler, "_torch_gpu_uuid", lambda: torch_uuid)


# ── energy measurement ─────────────────────────────────────────────────────────

def test_counter_energy_is_exact(monkeypatch):
    """Counter path: energy = end - start, independent of block length."""
    fake = FakeNVML({"GPU-a": {"energy": [1_000_000, 4_600_000]}})   # +3600 J
    use_fake(monkeypatch, fake, torch_uuid="GPU-a")

    with Profiler(run_id="t", phase="inference") as prof:
        time.sleep(0.05)

    r = prof.result
    assert r["energy_method"] == "counter"
    assert r["energy_wh"] == pytest.approx(1.0)               # 3600 J = 1 Wh
    assert r["avg_power_w"] == pytest.approx(3600 / r["wall_time_s"], rel=1e-3)
    assert fake.shutdown_called


def test_selects_allocated_gpu_by_uuid(monkeypatch):
    """On a 2-GPU node the GPU PyTorch uses is measured, not index 0."""
    fake = FakeNVML({
        "GPU-neighbour": {"energy": [0, 999_000_000]},
        "GPU-mine":      {"energy": [0, 7_200_000]},             # 2 Wh
    }, index0="GPU-neighbour")
    use_fake(monkeypatch, fake, torch_uuid="GPU-mine")

    with Profiler(run_id="t", phase="training") as prof:
        time.sleep(0.05)

    assert prof.result["gpu_uuid"] == "GPU-mine"
    assert prof.result["gpu_selected_by"] == "uuid"
    assert prof.result["energy_wh"] == pytest.approx(2.0)


def test_falls_back_to_index0_without_uuid(monkeypatch):
    fake = FakeNVML({"GPU-only": {"energy": [0, 3_600_000]}})
    use_fake(monkeypatch, fake, torch_uuid=None)

    with Profiler(run_id="t") as prof:
        time.sleep(0.05)

    assert prof.result["gpu_selected_by"] == "index0"
    assert prof.result["energy_wh"] == pytest.approx(1.0)


def test_sampled_fallback_when_counter_unsupported(monkeypatch):
    fake = FakeNVML({"GPU-a": {"energy": None, "power": [150_000]}})  # 150 W
    use_fake(monkeypatch, fake, torch_uuid="GPU-a")

    with Profiler(run_id="t") as prof:
        time.sleep(0.5)

    r = prof.result
    assert r["energy_method"] == "sampled"
    assert r["avg_power_w"] == pytest.approx(150.0)
    assert r["energy_wh"] == pytest.approx(150.0 * r["wall_time_s"] / 3600,
                                           rel=1e-3)
    assert r["power_samples"] >= 1


def test_failed_samples_skipped_not_zero(monkeypatch):
    """A failed read must not pull the average power down."""
    fake = FakeNVML({"GPU-a": {"energy": None,
                               "power": [RuntimeError("timeout"), 200_000]}})
    use_fake(monkeypatch, fake, torch_uuid="GPU-a")

    with Profiler(run_id="t") as prof:
        time.sleep(0.7)

    r = prof.result
    assert r["avg_power_w"] == pytest.approx(200.0)
    assert r["power_sample_failures"] >= 1


def test_unavailable_without_nvml():
    with Profiler(run_id="t") as prof:
        time.sleep(0.05)
    r = prof.result
    assert r["energy_method"] == "unavailable"
    assert r["energy_wh"] is None
    assert r["avg_power_w"] is None


# ── timing ─────────────────────────────────────────────────────────────────────

def test_wall_time_positive():
    with Profiler(run_id="t") as prof:
        time.sleep(0.3)
    assert prof.result["wall_time_s"] > 0.2


def test_time_per_epoch_uses_planned_epochs():
    with Profiler(run_id="t", num_epochs=5) as prof:
        time.sleep(0.2)
    expected = prof.result["wall_time_s"] / 5
    assert prof.result["time_per_epoch_s"] == pytest.approx(expected, abs=1e-3)


def test_time_per_epoch_prefers_epochs_run():
    """Early stopping: the actual epoch count overrides the planned one."""
    with Profiler(run_id="t", num_epochs=500) as prof:
        time.sleep(0.2)
        prof.epochs_run = 4
    expected = prof.result["wall_time_s"] / 4
    assert prof.result["time_per_epoch_s"] == pytest.approx(expected, abs=1e-3)


def test_time_per_epoch_none_without_epochs():
    with Profiler(run_id="t", phase="inference") as prof:
        pass
    assert prof.result["time_per_epoch_s"] is None


# ── result shape + logging ─────────────────────────────────────────────────────

def test_metrics_keys_present():
    with Profiler(run_id="t", num_epochs=10) as prof:
        pass
    expected = {"wall_time_s", "time_per_epoch_s", "peak_vram_mb",
                "avg_gpu_pct", "avg_power_w", "energy_wh", "energy_method",
                "gpu_uuid", "gpu_selected_by", "power_samples",
                "power_sample_failures"}
    assert expected.issubset(prof.result.keys())
    assert "co2_grams" not in prof.result          # derived later, not here


def test_logs_started_and_completed():
    logger = MockLogger()
    with Profiler(run_id="t", logger=logger, phase="training"):
        pass
    types = [e[0] for e in logger.events]
    assert types == ["training.started", "training.completed"]
    assert logger.events[1][1]["energy_method"] == "unavailable"


def test_exception_logged_and_propagates():
    logger = MockLogger()
    with pytest.raises(RuntimeError):
        with Profiler(run_id="t", logger=logger) as prof:
            raise RuntimeError("simulated failure")
    assert [e[0] for e in logger.events][-1] == "training.failed"
    assert prof.result["wall_time_s"] >= 0          # metrics still recorded


def test_works_without_logger():
    with Profiler(run_id="t", logger=None) as prof:
        pass
    assert prof.result["wall_time_s"] >= 0


# ── real hardware (skipped without a CUDA GPU) ─────────────────────────────────

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_real_gpu_measures_energy(monkeypatch):
    monkeypatch.undo()                              # use the real NVML helpers
    a = torch.randn(4096, 4096, device="cuda")
    with Profiler(run_id="t") as prof:
        for _ in range(50):
            a = a @ a
            a = a / a.norm()
    r = prof.result
    assert r["energy_method"] in ("counter", "sampled")
    assert r["energy_wh"] > 0
    assert r["peak_vram_mb"] > 0