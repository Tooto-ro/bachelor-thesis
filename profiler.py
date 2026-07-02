"""
profiler.py — Context manager that measures resource usage during training/inference.

Wraps a training or inference block and returns a dict of resource metrics
that can be passed directly to db.store_metrics().

Usage:
    from profiler import Profiler

    with Profiler(run_id, logger, phase="training", num_epochs=200) as prof:
        # your training loop here
        pass

    metrics = prof.result  # pass straight to db.store_metrics()
"""

import subprocess
import threading
import time
import traceback
from contextlib import contextmanager
import psutil
import torch
import config

# nvidia-smi helpers
def _read_gpu_stats():
    """
    Query nvidia-smi for current GPU power draw (W) and utilization (%).
    Returns (power_w, utilization_pct) or (0.0, 0.0) if unavailable.
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=power.draw,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2,
        )
        if result.returncode != 0:
            return 0.0, 0.0
        parts = result.stdout.strip().split(",")
        power_w = float(parts[0].strip())
        util_pct = float(parts[1].strip())
        return power_w, util_pct
    except Exception:
        return 0.0, 0.0

# profiler
class Profiler:
    """
    Context manager that profiles a training or inference block.

    Args:
        run_id      : UUID string of the current run (from db.create_run)
        logger      : Logger instance (optional — pass None to skip logging)
        phase       : "training" or "inference"
        num_epochs  : total epochs planned (used to compute time_per_epoch_s)
        extra_context: dict of extra fields to include in log events (e.g. hyperparams)
    """

    def __init__(self, run_id: str, logger=None, phase: str = "training", num_epochs: int = None, extra_context: dict = None,):
        self.run_id = run_id
        self.logger = logger
        self.phase = phase
        self.num_epochs = num_epochs
        self.extra_context = extra_context or {}
        self.result = {}

        self._power_samples = []
        self._gpu_pct_samples = []
        self._stop_sampling = threading.Event()
        self._sample_thread = None

    # context manager
    def __enter__(self):
        # reset VRAM peak counter
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        # start background sampler
        self._stop_sampling.clear()
        self._sample_thread = threading.Thread(target=self._sampler, daemon=True)
        self._sample_thread.start()

        # record start time
        self._start_time = time.perf_counter()

        # log run.started
        if self.logger:
            self.logger.log(f"{self.phase}.started", {
                "run_id": self.run_id,
                **self.extra_context,
            })

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # stop sampler
        self._stop_sampling.set()
        if self._sample_thread:
            self._sample_thread.join(timeout=2)

        wall_time_s = time.perf_counter() - self._start_time

        # compute resource metrics
        peak_vram_mb = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
            if torch.cuda.is_available()
            else 0.0
        )

        avg_power_w  = (
            sum(self._power_samples) / len(self._power_samples)
            if self._power_samples else 0.0
        )
        avg_gpu_pct  = (
            sum(self._gpu_pct_samples) / len(self._gpu_pct_samples)
            if self._gpu_pct_samples else 0.0
        )

        # energy: average power (W) * time (h) = Wh
        # NOTE: energy_wh is the measured ground truth. CO2 is intentionally
        # NOT computed here — it is a derived estimate that depends on the
        # environment's PUE and grid carbon intensity, and is calculated in
        # the analysis layer (energy_wh * pue * carbon_intensity).
        energy_wh   = avg_power_w * (wall_time_s / 3600)

        time_per_epoch_s = (
            wall_time_s / self.num_epochs
            if self.num_epochs and self.num_epochs > 0
            else None
        )

        self.result = {
            "wall_time_s":      round(wall_time_s, 4),
            "time_per_epoch_s": round(time_per_epoch_s, 4) if time_per_epoch_s else None,
            "peak_vram_mb":     round(peak_vram_mb, 2),
            "avg_gpu_pct":      round(avg_gpu_pct, 2),
            "avg_power_w":      round(avg_power_w, 2),
            "energy_wh":        round(energy_wh, 6),
        }

        if exc_type is not None:
            # exception inside the block — log failure
            error_msg = "".join(traceback.format_exception(exc_type, exc_val, exc_tb))
            if self.logger:
                self.logger.log(f"{self.phase}.failed", {
                    "run_id": self.run_id,
                    "error":  str(exc_val),
                    **self.result,
                })
            # do not suppress the exception
            return False

        # clean exit — log completion
        if self.logger:
            self.logger.log(f"{self.phase}.completed", {
                "run_id": self.run_id,
                **self.result,
            })

        return False

    # background sampler
    def _sampler(self):
        """Sample GPU power and utilization every PROFILER_SAMPLE_INTERVAL_S seconds."""
        while not self._stop_sampling.is_set():
            power_w, util_pct = _read_gpu_stats()
            self._power_samples.append(power_w)
            self._gpu_pct_samples.append(util_pct)
            time.sleep(config.PROFILER_SAMPLE_INTERVAL_S)