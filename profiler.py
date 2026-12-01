"""
profiler.py — measures GPU energy, power, utilisation, VRAM and wall time for
a training or inference block.

Energy, in order of preference:
    counter      NVML total-energy counter (millijoules), read right before and
                 right after the block. Exact for the selected GPU, independent
                 of block length. Supported on Volta and newer (A40: yes).
    sampled      Fallback when the counter is unsupported (e.g. some consumer
                 GPUs): NVML power samples every PROFILER_SAMPLE_INTERVAL_S,
                 mean power x wall time. Failed reads are skipped and counted,
                 never averaged in as 0 W.
    unavailable  No NVIDIA GPU / NVML: energy and power are None.

GPU selection: the NVML device is looked up by the UUID of the GPU PyTorch is
using, so on a multi-GPU node (VSC-5: 2x A40) only the allocated GPU is
measured. If the UUID can't be determined, NVML index 0 is used and recorded
as such ("gpu_selected_by": "index0").

Energy is GPU-only (no CPU / DRAM) and nothing is subtracted for idle power.
CO2 is NOT computed here — it is derived in the analysis layer
(energy_wh x PUE x carbon intensity).

Usage:
    with Profiler(run_id, logger, phase="training", num_epochs=500) as prof:
        ...                     # training loop
        prof.epochs_run = n     # optional: actual epochs, for time_per_epoch_s
    metrics = prof.result       # pass straight to db.store_*_metrics()
"""

import threading
import time
import traceback

import torch

import config


# ── NVML helpers ───────────────────────────────────────────────────────────────
def _nvml():
    """Initialised pynvml module, or None if NVML is unavailable."""
    try:
        import pynvml                       # provided by the nvidia-ml-py package
        pynvml.nvmlInit()
        return pynvml
    except Exception:
        return None


def _torch_gpu_uuid():
    """UUID of the GPU PyTorch is using, in NVML form ('GPU-...'), or None."""
    if not torch.cuda.is_available():
        return None
    try:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        uuid = str(props.uuid)
    except Exception:
        return None
    return uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"


def _select_handle(nvml):
    """(handle, uuid, selected_by) for the GPU to measure, or (None, None, None)."""
    uuid = _torch_gpu_uuid()
    if uuid:
        try:
            return nvml.nvmlDeviceGetHandleByUUID(uuid.encode()), uuid, "uuid"
        except Exception:
            pass
    try:
        return nvml.nvmlDeviceGetHandleByIndex(0), None, "index0"
    except Exception:
        return None, None, None


def _r(value, digits):
    return round(value, digits) if value is not None else None


# ── profiler ───────────────────────────────────────────────────────────────────
class Profiler:
    """
    Context manager that profiles a training or inference block.

    Args:
        run_id       : run id (for log events)
        logger       : Logger instance, or None
        phase        : "training" or "inference" (prefix of the log events)
        num_epochs   : planned epochs; used for time_per_epoch_s unless
                       epochs_run is set inside the block
        extra_context: extra fields for the started-event (e.g. hyperparams)
    """

    def __init__(self, run_id: str, logger=None, phase: str = "training",
                 num_epochs: int = None, extra_context: dict = None):
        self.run_id        = run_id
        self.logger        = logger
        self.phase         = phase
        self.num_epochs    = num_epochs
        self.extra_context = extra_context or {}
        self.epochs_run    = None          # trainers may set the actual count
        self.result        = {}

        self._nvml          = None
        self._handle        = None
        self._gpu_uuid      = None
        self._selected_by   = None
        self._energy_start  = None          # mJ
        self._power_w       = []
        self._util_pct      = []
        self._failed        = 0
        self._stop          = threading.Event()
        self._thread        = None

    # ── context manager ────────────────────────────────────────────────────────
    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()        # don't attribute earlier work
            torch.cuda.reset_peak_memory_stats()

        self._nvml = _nvml()
        if self._nvml is not None:
            self._handle, self._gpu_uuid, self._selected_by = \
                _select_handle(self._nvml)

        if self._handle is not None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._sampler, daemon=True)
            self._thread.start()
            try:
                self._energy_start = \
                    self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)
            except Exception:
                self._energy_start = None   # counter unsupported -> sampled

        self._start_time = time.perf_counter()

        if self.logger:
            self.logger.log(f"{self.phase}.started", {
                "run_id": self.run_id,
                **self.extra_context,
            })
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if torch.cuda.is_available():
            torch.cuda.synchronize()        # include all queued GPU work
        wall_time_s = time.perf_counter() - self._start_time

        energy_end = None
        if self._handle is not None and self._energy_start is not None:
            try:
                energy_end = \
                    self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)
            except Exception:
                energy_end = None

        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass

        # ── energy / power ─────────────────────────────────────────────────────
        if energy_end is not None:
            method   = "counter"
            energy_j = (energy_end - self._energy_start) / 1000.0
            avg_power_w = energy_j / wall_time_s if wall_time_s > 0 else None
        elif self._power_w:
            method      = "sampled"
            avg_power_w = sum(self._power_w) / len(self._power_w)
            energy_j    = avg_power_w * wall_time_s
        else:
            method, energy_j, avg_power_w = "unavailable", None, None

        energy_wh   = energy_j / 3600.0 if energy_j is not None else None
        avg_gpu_pct = (sum(self._util_pct) / len(self._util_pct)
                       if self._util_pct else None)

        peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)
                        if torch.cuda.is_available() else None)

        epochs = self.epochs_run or self.num_epochs
        time_per_epoch_s = wall_time_s / epochs if epochs else None

        self.result = {
            "wall_time_s":           round(wall_time_s, 4),
            "time_per_epoch_s":      _r(time_per_epoch_s, 4),
            "peak_vram_mb":          _r(peak_vram_mb, 2),
            "avg_gpu_pct":           _r(avg_gpu_pct, 2),
            "avg_power_w":           _r(avg_power_w, 2),
            "energy_wh":             _r(energy_wh, 8),
            # measurement provenance (logged; not DB columns)
            "energy_method":         method,
            "gpu_uuid":              self._gpu_uuid,
            "gpu_selected_by":       self._selected_by,
            "power_samples":         len(self._power_w),
            "power_sample_failures": self._failed,
        }

        if exc_type is not None:
            if self.logger:
                self.logger.log(f"{self.phase}.failed", {
                    "run_id": self.run_id,
                    "error":  str(exc_val),
                    "traceback": "".join(traceback.format_exception(
                        exc_type, exc_val, exc_tb)),
                    **self.result,
                })
            return False                    # never swallow the exception

        if self.logger:
            self.logger.log(f"{self.phase}.completed", {
                "run_id": self.run_id,
                **self.result,
            })
        return False

    # ── background sampler (power fallback + utilisation) ──────────────────────
    def _sampler(self):
        while not self._stop.is_set():
            try:
                power_w = self._nvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
                util    = self._nvml.nvmlDeviceGetUtilizationRates(self._handle).gpu
                self._power_w.append(power_w)
                self._util_pct.append(util)
            except Exception:
                self._failed += 1           # skipped, never counted as 0 W
            self._stop.wait(config.PROFILER_SAMPLE_INTERVAL_S)