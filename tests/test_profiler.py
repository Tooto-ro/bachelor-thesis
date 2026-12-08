"""
tests/test_profiler.py
Tests for profiler.py.

NVML is mocked with a fake module, so the energy logic (counter, sampled
fallback, failed samples, GPU selection) is tested without a GPU. One extra
test runs the real profiler and is skipped when no CUDA GPU is present.
"""

import sys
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
    index0         : uuid NVML lists first (index 0); the rest follow
    """

    def __init__(self, devices, index0=None):
        self.devices = devices
        self.index0  = index0 or next(iter(devices))
        self.order   = [self.index0] + [u for u in devices if u != self.index0]
        self._energy_calls = {u: 0 for u in devices}
        self._power_calls  = {u: 0 for u in devices}
        self.shutdown_called = False

    def nvmlDeviceGetHandleByUUID(self, uuid_bytes):
        uuid = uuid_bytes.decode()
        if uuid not in self.devices:
            raise RuntimeError("unknown uuid")
        return uuid

    def nvmlDeviceGetHandleByIndex(self, index):
        return self.order[index]

    def nvmlDeviceGetCount(self):
        return len(self.order)

    def nvmlDeviceGetUUID(self, handle):
        return handle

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
def no_real_nvml(monkeypatch, tmp_path):
    """Default: no NVML and no RAPL (deterministic). Tests opt in to fakes."""
    monkeypatch.setattr(profiler, "_nvml", lambda: None)
    monkeypatch.setattr(profiler, "_torch_gpu_uuid", lambda: None)
    monkeypatch.setattr(profiler, "RAPL_ROOT", tmp_path / "no_rapl")
    monkeypatch.setattr(profiler, "CPU_ROOT", tmp_path / "no_cpu")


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


def test_uuid_matched_in_any_format(monkeypatch):
    """PyTorch's UUID without 'GPU-' / in upper case still finds the right GPU."""
    fake = FakeNVML({
        "GPU-aaaa-1111": {"energy": [0, 999_000_000]},
        "GPU-bbbb-2222": {"energy": [0, 3_600_000]},             # 1 Wh
    }, index0="GPU-aaaa-1111")
    use_fake(monkeypatch, fake, torch_uuid="BBBB-2222")

    with Profiler(run_id="t") as prof:
        time.sleep(0.05)

    assert prof.result["gpu_selected_by"] == "uuid"
    assert prof.result["gpu_uuid"] == "GPU-bbbb-2222"
    assert prof.result["energy_wh"] == pytest.approx(1.0)


def test_single_visible_gpu_is_ours(monkeypatch):
    """No usable UUID, one GPU visible (SLURM hides the other) -> only_gpu."""
    fake = FakeNVML({"GPU-only": {"energy": [0, 3_600_000]}})
    use_fake(monkeypatch, fake, torch_uuid="GPU-garbage")

    with Profiler(run_id="t") as prof:
        time.sleep(0.05)

    assert prof.result["gpu_selected_by"] == "only_gpu"
    assert prof.result["gpu_uuid"] == "GPU-only"
    assert prof.result["energy_wh"] == pytest.approx(1.0)


def test_falls_back_to_index0_without_uuid(monkeypatch):
    """No UUID and two GPUs visible -> index 0, flagged as such."""
    fake = FakeNVML({
        "GPU-first":  {"energy": [0, 3_600_000]},
        "GPU-second": {"energy": [0, 7_200_000]},
    })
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
                "peak_vram_reserved_mb", "peak_ram_mb", "ram_method",
                "avg_gpu_pct", "avg_power_w", "energy_wh", "energy_method",
                "gpu_uuid", "gpu_selected_by", "power_samples",
                "power_sample_failures", "cpu_energy_wh", "cpu_avg_power_w",
                "cpu_energy_method", "cpu_socket_exclusive"}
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
    assert r["peak_vram_reserved_mb"] >= r["peak_vram_mb"]

# ── RAM ────────────────────────────────────────────────────────────────────────

def _fake_ram(monkeypatch, rss_values, reset_ok, hwm=None):
    """rss_values are returned in turn (last one repeats)."""
    calls = {"n": 0}
    def rss():
        v = rss_values[min(calls["n"], len(rss_values) - 1)]
        calls["n"] += 1
        return v
    monkeypatch.setattr(profiler, "_rss_mb", rss)
    monkeypatch.setattr(profiler, "_reset_peak_rss", lambda: reset_ok)
    monkeypatch.setattr(profiler, "_peak_rss_mb", lambda: hwm)


def test_ram_uses_kernel_peak_when_reset_works(monkeypatch):
    _fake_ram(monkeypatch, [1000.0], reset_ok=True, hwm=1500.0)
    with Profiler(run_id="t") as prof:
        pass
    assert prof.result["ram_method"] == "hwm"
    assert prof.result["peak_ram_mb"] == pytest.approx(1500.0)


def test_ram_sampled_fallback_takes_maximum(monkeypatch):
    _fake_ram(monkeypatch, [800.0, 1200.0, 900.0], reset_ok=False)
    with Profiler(run_id="t") as prof:
        time.sleep(0.5)                 # a few sampler ticks
    assert prof.result["ram_method"] == "sampled"
    assert prof.result["peak_ram_mb"] == pytest.approx(1200.0)


def test_ram_unavailable(monkeypatch):
    _fake_ram(monkeypatch, [None], reset_ok=False)
    with Profiler(run_id="t") as prof:
        pass
    assert prof.result["ram_method"] == "unavailable"
    assert prof.result["peak_ram_mb"] is None


def test_ram_measured_without_gpu():
    """CPU-only runs (no NVML) still get a RAM measurement on Linux/psutil."""
    with Profiler(run_id="t") as prof:
        pass
    if profiler._rss_mb() is not None:
        assert prof.result["peak_ram_mb"] > 0


def test_vram_none_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with Profiler(run_id="t") as prof:
        pass
    assert prof.result["peak_vram_mb"] is None
    assert prof.result["peak_vram_reserved_mb"] is None


@pytest.mark.skipif(profiler._proc_status_mb("VmRSS") is None,
                    reason="needs Linux /proc")
def test_real_peak_ram_sees_temporary_allocation():
    """A 200 MB buffer created and freed inside the block must show up in the
    peak, even though the process RSS drops again before the block ends."""
    before = profiler._rss_mb()
    with Profiler(run_id="t") as prof:
        buf = b"x" * (200 * 1024 * 1024)    # written -> really resident
        del buf
    assert prof.result["peak_ram_mb"] >= before + 150


# ── CPU energy (RAPL) ──────────────────────────────────────────────────────────

class FakeSysfs:
    """A fake /sys with 2 sockets x 4 CPUs and one RAPL package per socket
    (plus a core sub-domain that must be ignored)."""

    def __init__(self, root, max_uj=10_000_000_000, start=1_000_000):
        if sys.platform == "win32":
            # RAPL is Linux-only, and Windows can't create the "intel-rapl:0"
            # folder names (':' is not allowed). These tests run on Linux/VSC.
            pytest.skip("RAPL sysfs layout needs Linux")
        self.rapl = root / "powercap"
        self.cpu  = root / "cpu"
        for c in range(8):
            t = self.cpu / f"cpu{c}" / "topology"
            t.mkdir(parents=True)
            (t / "physical_package_id").write_text(str(c // 4))
        for pkg in (0, 1):
            d = self.rapl / f"intel-rapl:{pkg}"
            d.mkdir(parents=True)
            (d / "name").write_text(f"package-{pkg}")
            (d / "max_energy_range_uj").write_text(str(max_uj))
            self.set(pkg, start)
            sub = self.rapl / f"intel-rapl:{pkg}:0"
            sub.mkdir()
            (sub / "name").write_text("core")
            (sub / "max_energy_range_uj").write_text(str(max_uj))
            (sub / "energy_uj").write_text(str(start))

    def set(self, pkg, uj, sub=False):
        name = f"intel-rapl:{pkg}:0" if sub else f"intel-rapl:{pkg}"
        (self.rapl / name / "energy_uj").write_text(str(uj))


@pytest.fixture
def fake_rapl(monkeypatch, tmp_path):
    fs = FakeSysfs(tmp_path / "sys")
    monkeypatch.setattr(profiler, "RAPL_ROOT", fs.rapl)
    monkeypatch.setattr(profiler, "CPU_ROOT", fs.cpu)
    return fs


def _job_on(monkeypatch, cpus):
    monkeypatch.setattr(profiler, "_job_cpus", lambda: set(cpus))


def test_rapl_counts_only_the_jobs_socket(monkeypatch, fake_rapl):
    _job_on(monkeypatch, [0, 1, 2, 3])                 # all of socket 0
    with Profiler(run_id="t") as prof:
        fake_rapl.set(0, 1_000_000 + 3_600_000_000)    # +3600 J = 1 Wh
        fake_rapl.set(1, 1_000_000 + 7_200_000_000)    # other socket: ignored
        fake_rapl.set(0, 9_999_999, sub=True)          # sub-domain: ignored
    r = prof.result
    assert r["cpu_energy_method"] == "rapl"
    assert r["cpu_energy_wh"] == pytest.approx(1.0)
    assert r["cpu_packages"] == [0]
    assert r["cpu_socket_exclusive"] is True


def test_rapl_handles_counter_wrap(monkeypatch, tmp_path):
    fs = FakeSysfs(tmp_path / "sys", max_uj=10_000_000, start=9_000_000)
    monkeypatch.setattr(profiler, "RAPL_ROOT", fs.rapl)
    monkeypatch.setattr(profiler, "CPU_ROOT", fs.cpu)
    _job_on(monkeypatch, [0, 1, 2, 3])
    with Profiler(run_id="t") as prof:
        fs.set(0, 1_000_000)          # wrapped: 9.0 -> 10.0 (max) -> 1.0 J
    r = prof.result
    assert r["cpu_energy_wh"] == pytest.approx(2.0 / 3600, abs=1e-8)   # 2 J
    assert r["cpu_counter_wraps"] == 1


def test_rapl_sums_over_many_wraps(monkeypatch, tmp_path):
    """Long runs wrap repeatedly; each tick's delta is added up."""
    fs = FakeSysfs(tmp_path / "sys", max_uj=10_000_000, start=0)
    monkeypatch.setattr(profiler, "RAPL_ROOT", fs.rapl)
    monkeypatch.setattr(profiler, "CPU_ROOT", fs.cpu)
    _job_on(monkeypatch, [0, 1, 2, 3])
    with Profiler(run_id="t") as prof:
        meter = prof._rapl
        for v in (6_000_000, 2_000_000, 8_000_000, 4_000_000):
            fs.set(0, v)
            meter.sample()            # as the sampler thread would
    # 6 + 6 (wrap) + 6 + 6 (wrap) = 24 J
    assert prof.result["cpu_energy_wh"] == pytest.approx(24.0 / 3600, abs=1e-8)


def test_rapl_shared_socket_is_flagged(monkeypatch, fake_rapl):
    _job_on(monkeypatch, [0, 1])                       # half of socket 0
    with Profiler(run_id="t") as prof:
        pass
    assert prof.result["cpu_packages"] == [0]
    assert prof.result["cpu_socket_exclusive"] is False


def test_rapl_job_on_both_sockets(monkeypatch, fake_rapl):
    _job_on(monkeypatch, [2, 3, 4, 5])
    with Profiler(run_id="t") as prof:
        fake_rapl.set(0, 1_000_000 + 1_800_000_000)    # 0.5 Wh
        fake_rapl.set(1, 1_000_000 + 1_800_000_000)    # 0.5 Wh
    assert prof.result["cpu_packages"] == [0, 1]
    assert prof.result["cpu_energy_wh"] == pytest.approx(1.0)


def test_rapl_unavailable_without_sysfs():
    with Profiler(run_id="t") as prof:
        pass
    assert prof.result["cpu_energy_method"] == "unavailable"
    assert prof.result["cpu_energy_wh"] is None


def test_rapl_unavailable_when_unreadable(monkeypatch, fake_rapl):
    _job_on(monkeypatch, [0, 1, 2, 3])
    real = profiler._read_uj
    def deny(path):
        if path.name == "energy_uj":
            raise PermissionError("root only")
        return real(path)
    monkeypatch.setattr(profiler, "_read_uj", deny)
    with Profiler(run_id="t") as prof:
        pass
    assert prof.result["cpu_energy_method"] == "unavailable"


def test_rapl_unavailable_without_affinity(monkeypatch, fake_rapl):
    _job_on(monkeypatch, [])                           # e.g. Windows -> None/empty
    with Profiler(run_id="t") as prof:
        pass
    assert prof.result["cpu_energy_method"] == "unavailable"


# ── device="cpu" (CPU runs) ────────────────────────────────────────────────────

def test_cpu_run_does_not_measure_gpu(monkeypatch):
    """A CPU run on a GPU node: NVML is never opened, GPU energy and VRAM are
    empty, but RAM is still measured and the device is recorded."""
    fake = FakeNVML({"GPU-a": {"energy": [0, 3_600_000]}})
    use_fake(monkeypatch, fake, torch_uuid="GPU-a")
    with Profiler(run_id="t", device="cpu") as prof:
        pass
    r = prof.result
    assert r["device"] == "cpu"
    assert r["energy_method"] == "not_used"
    assert r["energy_wh"] is None and r["peak_vram_mb"] is None
    assert fake._energy_calls["GPU-a"] == 0          # GPU never touched
    if profiler._rss_mb() is not None:
        assert r["peak_ram_mb"] > 0


def test_device_recorded_for_gpu_runs(monkeypatch):
    fake = FakeNVML({"GPU-a": {"energy": [0, 3_600_000]}})
    use_fake(monkeypatch, fake, torch_uuid="GPU-a")
    with Profiler(run_id="t", device="cuda") as prof:
        pass
    assert prof.result["device"] == "cuda"
    assert prof.result["energy_method"] == "counter"


def test_device_accepts_torch_device(monkeypatch):
    class Dev:                       # stands in for torch.device("cpu")
        type = "cpu"
    with Profiler(run_id="t", device=Dev()) as prof:
        pass
    assert prof.result["device"] == "cpu"