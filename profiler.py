"""
profiler.py — measures GPU energy, power, utilisation, VRAM, RAM and wall time
for a training or inference block.

Energy, in order of preference:
    counter      NVML total-energy counter (millijoules), read right before and
                 right after the block. Exact for the selected GPU, independent
                 of block length. Supported on Volta and newer (A40: yes).
    sampled      Fallback when the counter is unsupported (e.g. some consumer
                 GPUs): NVML power samples every PROFILER_SAMPLE_INTERVAL_S,
                 mean power x wall time. Failed reads are skipped and counted,
                 never averaged in as 0 W.
    unavailable  No NVIDIA GPU / NVML: energy and power are None.

GPU selection: the NVML device is matched to the UUID of the GPU PyTorch is
using, so on a multi-GPU node (VSC-5: 2x A40) only the allocated GPU is
measured ("gpu_selected_by": "uuid"). If the UUID can't be matched but NVML
sees exactly one GPU (SLURM hides the neighbour's), that one is ours
("only_gpu"). Otherwise NVML index 0 is used and recorded as "index0".

Memory:
    peak_vram_mb           peak memory PyTorch ALLOCATED for tensors in the block
    peak_vram_reserved_mb  peak memory PyTorch's caching allocator RESERVED on
                           the GPU (>= allocated; closer to what nvidia-smi
                           shows, still without the ~0.3-0.5 GB CUDA context)
    peak_ram_mb            peak resident memory (RSS) of the whole process in
                           the block — includes the loaded dataset and the
                           Python/PyTorch runtime, not only the model.
                           Method, in order of preference:
                             hwm      Linux: the kernel's peak-RSS counter
                                      (VmHWM), reset at the start of the block
                                      via /proc/self/clear_refs -> exact
                             sampled  RSS read every PROFILER_SAMPLE_INTERVAL_S
                                      plus at start/end, maximum taken (other
                                      OSes, e.g. the Windows laptop, via psutil)

CPU energy (cpu_energy_wh), measured alongside the GPU in every run:
    rapl         Linux RAPL package counters (/sys/class/powercap/intel-rapl:N,
                 also used for AMD CPUs). Only the CPU socket(s) the job's
                 cores are on are read. The counters wrap around at
                 max_energy_range_uj, which a long run can pass, so they are
                 read on every sampler tick and the wrap-corrected
                 differences summed.
                 A package counter covers cores + uncore of the WHOLE socket:
                 if the job does not own all cores of that socket
                 (cpu_socket_exclusive = False), other jobs' CPU work is
                 included. DRAM itself is not covered (no DRAM domain on AMD).
    unavailable  No readable RAPL (non-Linux, no permission, no sysfs).

GPU energy (energy_wh) and CPU energy (cpu_energy_wh) are stored separately;
nothing is subtracted for idle power. For a CPU run (device="cpu") the GPU is
not measured at all: energy_wh / VRAM are None and energy_method is
"not_used" — CPU energy and RAM are still measured.
CO2 is NOT computed here — it is derived in the analysis layer
(energy_wh x PUE x carbon intensity).

Usage:
    with Profiler(run_id, logger, phase="training", num_epochs=500) as prof:
        ...                     # training loop
        prof.epochs_run = n     # optional: actual epochs, for time_per_epoch_s
    metrics = prof.result       # pass straight to db.store_*_metrics()
"""

import os
import re
import threading
import time
import traceback
from pathlib import Path

import torch

import config


# ── RAM helpers ────────────────────────────────────────────────────────────────
def _proc_status_mb(field: str):
    """A memory field of /proc/self/status (e.g. 'VmRSS', 'VmHWM') in MB,
    or None where /proc is unavailable (non-Linux)."""
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) / 1024.0      # kB -> MB
    except Exception:
        pass
    return None


def _rss_mb():
    """Current resident memory of this process in MB, or None."""
    mb = _proc_status_mb("VmRSS")
    if mb is not None:
        return mb
    try:
        import psutil                       # e.g. the Windows laptop
        return psutil.Process().memory_info().rss / (1024 ** 2)
    except Exception:
        return None


def _reset_peak_rss() -> bool:
    """Reset the kernel's peak-RSS counter (Linux >= 4.0). True on success."""
    try:
        with open("/proc/self/clear_refs", "w", encoding="ascii") as f:
            f.write("5")
        return True
    except Exception:
        return False


def _peak_rss_mb():
    """Peak resident memory since the last reset (Linux), or None."""
    return _proc_status_mb("VmHWM")


# ── CPU energy (RAPL) ──────────────────────────────────────────────────────────
RAPL_ROOT = Path("/sys/class/powercap")     # module-level so tests can redirect
CPU_ROOT  = Path("/sys/devices/system/cpu")


def _job_cpus():
    """Logical CPUs this process may run on (the SLURM allocation), or None."""
    try:
        return set(os.sched_getaffinity(0))
    except Exception:
        return None                         # e.g. Windows


def _cpu_package_map() -> dict:
    """{logical cpu: physical package (socket) id} for all online CPUs."""
    out = {}
    for d in CPU_ROOT.glob("cpu[0-9]*"):
        try:
            out[int(d.name[3:])] = int(
                (d / "topology" / "physical_package_id").read_text().strip())
        except Exception:
            continue
    return out


def _read_uj(path: Path) -> int:
    return int(path.read_text().strip())


class _RaplMeter:
    """Sums the energy of the RAPL package domains of the job's sockets,
    correcting counter wrap-around. sample() may be called from the sampler
    thread and from __exit__, so it is locked."""

    def __init__(self, domains, packages, exclusive):
        self.domains   = domains            # [(energy_uj path, max range uj)]
        self.packages  = packages           # sorted socket ids
        self.exclusive = exclusive          # job owns all CPUs of those sockets
        self.total_uj  = 0
        self.wraps     = 0
        self._last     = [_read_uj(p) for p, _ in domains]
        self._lock     = threading.Lock()

    @classmethod
    def create(cls):
        """A meter for the job's sockets, or None if RAPL is not readable."""
        cpus = _job_cpus()
        pkg_of = _cpu_package_map()
        if not cpus or not pkg_of:
            return None
        packages = sorted({pkg_of[c] for c in cpus if c in pkg_of})
        exclusive = all(c in cpus for c, p in pkg_of.items() if p in packages)

        domains = []
        for d in sorted(RAPL_ROOT.glob("intel-rapl:*")):
            if not re.fullmatch(r"intel-rapl:\d+", d.name):
                continue                    # sub-domains (cores) are inside it
            try:
                name = (d / "name").read_text().strip()      # "package-0"
                m = re.fullmatch(r"package-(\d+)", name)
                pkg = int(m.group(1)) if m else int(d.name.split(":")[1])
                if pkg not in packages:
                    continue
                energy = d / "energy_uj"
                _read_uj(energy)                             # readable?
                max_uj = _read_uj(d / "max_energy_range_uj")
            except Exception:
                continue
            domains.append((energy, max_uj))
        if not domains:
            return None
        try:
            return cls(domains, packages, exclusive)
        except Exception:
            return None

    def sample(self):
        with self._lock:
            for i, (path, max_uj) in enumerate(self.domains):
                try:
                    v = _read_uj(path)
                except Exception:
                    continue
                delta = v - self._last[i]
                if delta < 0:               # counter wrapped since last read
                    delta += max_uj
                    self.wraps += 1
                self.total_uj += delta
                self._last[i] = v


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


def _norm_uuid(uuid):
    """'GPU-CE5C70CF-...', b'...', 'ce5c70cf...' -> 'ce5c70cf...' (lowercase hex only)."""
    if isinstance(uuid, bytes):
        uuid = uuid.decode(errors="ignore")
    uuid = str(uuid).strip().lower()
    if uuid.startswith("gpu-"):
        uuid = uuid[4:]
    return uuid.replace("-", "")


def _nvml_uuid(nvml, handle):
    """UUID NVML reports for a handle ('GPU-...'), or None."""
    try:
        uuid = nvml.nvmlDeviceGetUUID(handle)
    except Exception:
        return None
    return uuid.decode() if isinstance(uuid, bytes) else str(uuid)


def _select_handle(nvml):
    """(handle, uuid, selected_by) for the GPU to measure, or (None, None, None).

    selected_by:
        uuid      PyTorch's GPU UUID matched an NVML device (exact)
        only_gpu  UUID not usable, but NVML sees exactly one GPU, so it is ours
                  (SLURM/cgroups hide the neighbour's GPU) -> also exact
        index0    UUID not usable and several GPUs visible: NVML index 0,
                  which may be the wrong GPU
    """
    torch_uuid = _torch_gpu_uuid()
    try:
        count = int(nvml.nvmlDeviceGetCount())
    except Exception:
        count = None

    if torch_uuid:
        want = _norm_uuid(torch_uuid)
        # compare against every visible device (format-tolerant)
        for i in range(count or 0):
            try:
                handle = nvml.nvmlDeviceGetHandleByIndex(i)
            except Exception:
                continue                    # e.g. a GPU hidden by cgroups
            uuid = _nvml_uuid(nvml, handle)
            if uuid and _norm_uuid(uuid) == want:
                return handle, uuid, "uuid"
        # direct lookup (needs NVML's exact 'GPU-...' form)
        try:
            return nvml.nvmlDeviceGetHandleByUUID(torch_uuid.encode()), torch_uuid, "uuid"
        except Exception:
            pass

    try:
        handle = nvml.nvmlDeviceGetHandleByIndex(0)
    except Exception:
        return None, None, None
    return handle, _nvml_uuid(nvml, handle), ("only_gpu" if count == 1 else "index0")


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
                 num_epochs: int = None, extra_context: dict = None,
                 device=None):
        self.run_id        = run_id
        # device="cpu": the GPU is not measured at all. Otherwise (None or
        # "cuda") the GPU is measured as before whenever one is visible.
        dev = getattr(device, "type", device)
        self._skip_gpu = dev == "cpu"
        self.device = dev or ("cuda" if torch.cuda.is_available() else "cpu")
        self._use_gpu = not self._skip_gpu and torch.cuda.is_available()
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
        self._ram_peak      = None          # MB, sampled maximum
        self._ram_hwm_reset = False
        self._rapl          = None
        self._stop          = threading.Event()
        self._thread        = None

    # ── context manager ────────────────────────────────────────────────────────
    def __enter__(self):
        if self._use_gpu:
            torch.cuda.synchronize()        # don't attribute earlier work
            torch.cuda.reset_peak_memory_stats()

        self._nvml = None if self._skip_gpu else _nvml()
        if self._nvml is not None:
            self._handle, self._gpu_uuid, self._selected_by = \
                _select_handle(self._nvml)

        # RAM: reset the kernel's peak counter, take a first reading
        self._ram_hwm_reset = _reset_peak_rss()
        self._sample_ram()
        self._rapl = _RaplMeter.create()    # None if RAPL is not readable

        # sampler runs always: RAM every tick, GPU power/util if a GPU handle
        self._stop.clear()
        self._thread = threading.Thread(target=self._sampler, daemon=True)
        self._thread.start()

        if self._handle is not None:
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
        if self._use_gpu:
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
        self._sample_ram()                  # final readings
        if self._rapl is not None:
            self._rapl.sample()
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
        elif self._skip_gpu:
            method, energy_j, avg_power_w = "not_used", None, None
        else:
            method, energy_j, avg_power_w = "unavailable", None, None

        energy_wh   = energy_j / 3600.0 if energy_j is not None else None
        avg_gpu_pct = (sum(self._util_pct) / len(self._util_pct)
                       if self._util_pct else None)

        peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)
                        if self._use_gpu else None)
        peak_vram_reserved_mb = (torch.cuda.max_memory_reserved() / (1024 ** 2)
                                 if self._use_gpu else None)

        hwm = _peak_rss_mb() if self._ram_hwm_reset else None
        if hwm is not None:
            ram_method   = "hwm"
            peak_ram_mb  = max(hwm, self._ram_peak or 0.0)
        elif self._ram_peak is not None:
            ram_method, peak_ram_mb = "sampled", self._ram_peak
        else:
            ram_method, peak_ram_mb = "unavailable", None

        epochs = self.epochs_run or self.num_epochs
        time_per_epoch_s = wall_time_s / epochs if epochs else None

        if self._rapl is not None:
            cpu_method      = "rapl"
            cpu_energy_wh   = self._rapl.total_uj / 3.6e9          # uJ -> Wh
            cpu_avg_power_w = (self._rapl.total_uj / 1e6 / wall_time_s
                               if wall_time_s > 0 else None)
            cpu_packages    = self._rapl.packages
            cpu_exclusive   = self._rapl.exclusive
        else:
            cpu_method, cpu_energy_wh, cpu_avg_power_w = "unavailable", None, None
            cpu_packages, cpu_exclusive = None, None

        self.result = {
            "device":                self.device,
            "wall_time_s":           round(wall_time_s, 4),
            "time_per_epoch_s":      _r(time_per_epoch_s, 4),
            "peak_vram_mb":          _r(peak_vram_mb, 2),
            "peak_vram_reserved_mb": _r(peak_vram_reserved_mb, 2),
            "peak_ram_mb":           _r(peak_ram_mb, 2),
            "avg_gpu_pct":           _r(avg_gpu_pct, 2),
            "avg_power_w":           _r(avg_power_w, 2),
            "energy_wh":             _r(energy_wh, 8),
            # measurement provenance (logged; not DB columns)
            "energy_method":         method,
            "gpu_uuid":              self._gpu_uuid,
            "gpu_selected_by":       self._selected_by,
            "power_samples":         len(self._power_w),
            "power_sample_failures": self._failed,
            "ram_method":            ram_method,
            "cpu_energy_wh":         _r(cpu_energy_wh, 8),
            "cpu_avg_power_w":       _r(cpu_avg_power_w, 2),
            "cpu_energy_method":     cpu_method,
            "cpu_socket_exclusive":  cpu_exclusive,
            "cpu_packages":          cpu_packages,
            "cpu_counter_wraps":     self._rapl.wraps if self._rapl else None,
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

    # ── background sampler (RAM; GPU power fallback + utilisation) ─────────────
    def _sample_ram(self):
        mb = _rss_mb()
        if mb is not None:
            self._ram_peak = mb if self._ram_peak is None else max(self._ram_peak, mb)

    def _sampler(self):
        while not self._stop.is_set():
            self._sample_ram()
            if self._rapl is not None:
                self._rapl.sample()
            if self._handle is not None:
                try:
                    power_w = self._nvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
                    util    = self._nvml.nvmlDeviceGetUtilizationRates(self._handle).gpu
                    self._power_w.append(power_w)
                    self._util_pct.append(util)
                except Exception:
                    self._failed += 1       # skipped, never counted as 0 W
            self._stop.wait(config.PROFILER_SAMPLE_INTERVAL_S)