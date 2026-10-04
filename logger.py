"""
logger.py — Structured event logger, one JSON file per event.

Backend selected by config.LOG_BACKEND (.env):
    local — files under config.LOG_DIR (cluster default, no services needed):
                {LOG_DIR}/{model}/{dataset}/{run_id}/{seq}_{ts}_{event}.json
    s3    — same layout as S3/MinIO keys under logs/..., with a local
            .jsonl fallback if the bucket is unreachable.

One Logger instance per run. Events are written by a background thread so
the training loop is never blocked.

Usage:
    logger = Logger(run_id="abc123", model="gcn", dataset="dblp")
    logger.log("run.started", {"lr": 0.001, "hidden_dim": 128})
    logger.log("epoch.completed", {"epoch": 1, "loss": 0.823})
    logger.flush()
    logger.close()
"""

import json
import os
import queue
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
import config

# ── console formatting ─────────────────────────────────────────────────────────

# events that mark a new phase — print a separator line before them.
# repeated per-step events (epoch.completed, search.trial, inference.pass)
# are NOT listed: they only get a separator when the event type changes.
SEPARATOR_EVENTS = {
    "search.started", "search.completed", "search.failed",
    "training.started", "training.completed", "training.failed",
    "inference.started", "inference.completed", "inference.failed",
    "inference.summary",
    "run.started", "run.completed", "run.failed",
    "ablation.started", "ablation.completed",
}

SEPARATOR = "-" * 60


def _fmt(value, spec=".4f"):
    """Format a number, tolerate None."""
    return format(value, spec) if value is not None else "-"


def _format_payload(event_type, payload):
    """Build a clean one-line summary of the most relevant payload fields."""
    p = payload

    # ── search (search.py) ─────────────────────────────────────────────────────
    if event_type == "search.started":
        return f"strategy={p.get('strategy')} | seed={p.get('seed')}"

    if event_type == "search.trial":
        if p.get("status") == "failed":
            return f"trial={p.get('trial'):<3} FAILED: {p.get('error')}"
        return (f"trial={p.get('trial'):<3} "
                f"val_macro_f1={_fmt(p.get('val_macro_f1'))}  "
                f"energy_wh={_fmt(p.get('energy_wh'))}  "
                f"config={p.get('config')}")

    if event_type == "search.completed":
        return (f"winner=trial {p.get('winner_trial')}  "
                f"val_macro_f1={_fmt(p.get('val_macro_f1'))}  "
                f"test_acc={_fmt(p.get('test_accuracy'))}  "
                f"search_energy={_fmt(p.get('search_total_energy_wh'))} Wh  "
                f"trials={p.get('search_n_trials')}")

    if event_type == "search.failed":
        return p.get("error", "unknown error")

    # ── profiler phases (training.* from trainer, inference.* wraps passes) ────
    if event_type in ("training.started", "inference.started"):
        parts = []
        if p.get("num_epochs"):
            parts.append(f"max_epochs={p['num_epochs']}")
        if p.get("n_passes"):
            parts.append(f"passes={p['n_passes']}")
        if p.get("n_test_nodes"):
            parts.append(f"test_nodes={p['n_test_nodes']}")
        if p.get("num_params"):
            parts.append(f"params={p['num_params']:,}")
        return "  ".join(parts) if parts else "started"

    if event_type in ("training.completed", "inference.completed"):
        return (f"wall={_fmt(p.get('wall_time_s'), '.2f')}s  "
                f"energy_wh={_fmt(p.get('energy_wh'))}  "
                f"peak_vram={_fmt(p.get('peak_vram_mb'), '.0f')}MB  "
                f"avg_gpu={_fmt(p.get('avg_gpu_pct'), '.0f')}%")

    if event_type in ("training.failed", "inference.failed"):
        return p.get("error", "unknown error")

    # ── per-step events ────────────────────────────────────────────────────────
    if event_type == "epoch.completed":
        return (f"epoch={p.get('epoch'):<4} "
                f"loss={_fmt(p.get('loss'))}  "
                f"val_loss={_fmt(p.get('val_loss'))}  "
                f"lr={_fmt(p.get('lr'), '.1e')}")

    if event_type == "inference.pass":
        return f"pass={p.get('pass'):<3} latency={_fmt(p.get('latency_ms'), '.2f')} ms"

    # ── inference summary (inference.py aggregates) ────────────────────────────
    if event_type == "inference.summary":
        return (f"p50={_fmt(p.get('latency_p50_ms'), '.2f')}ms  "
                f"p95={_fmt(p.get('latency_p95_ms'), '.2f')}ms  "
                f"throughput={_fmt(p.get('throughput_nodes_per_s'), '.0f')} nodes/s  "
                f"energy_wh={_fmt(p.get('energy_wh'))}")

    if event_type == "training.history":
        h = p.get("history", [])
        return f"winner trial={p.get('trial')} | {len(h)} epochs (full curve in log)"

    # ── ablation (future) ──────────────────────────────────────────────────────
    if event_type == "ablation.started":
        return f"type={p.get('type')} | target={p.get('target')}"

    if event_type == "ablation.completed":
        return (f"delta_acc={p.get('delta_acc', 0):+.4f}  "
                f"delta_energy_wh={p.get('delta_energy_wh', 0):+.4f}")

    # fallback — just dump the payload
    return str(p)


def _console_print(event_type, run_id, payload, last_event_type):
    """Print a clean formatted log line, with separator on event type change."""
    short_id  = run_id[:8] if run_id else "--------"
    summary   = _format_payload(event_type, payload)
    line      = f"[LOG] {event_type:<25} | run={short_id} | {summary}"

    needs_sep = (
        event_type in SEPARATOR_EVENTS or
        (last_event_type is not None and last_event_type != event_type)
    )
    if needs_sep:
        print(SEPARATOR)
    print(line)


# ── logger ─────────────────────────────────────────────────────────────────────

class Logger:
    def __init__(self, run_id: str, model: str, dataset: str):
        self.run_id  = run_id
        self.model   = model
        self.dataset = dataset

        self._queue            = queue.Queue()
        self._last_event_type  = None
        self._stop_event       = threading.Event()
        self._local_fallback   = Path(config.LOG_DIR) / f"{run_id}.jsonl"
        self._seq              = 0          # monotonic counter for unique keys
        self._seq_lock         = threading.Lock()

        self._backend = config.LOG_BACKEND
        if self._backend == "s3":
            import boto3                       # only needed for the s3 backend
            self._s3 = boto3.client(
                "s3",
                endpoint_url         = config.S3_ENDPOINT_URL,
                aws_access_key_id    = os.getenv("AWS_ACCESS_KEY_ID"),
                aws_secret_access_key= os.getenv("AWS_SECRET_ACCESS_KEY"),
                region_name          = config.AWS_REGION,
            )
            self._bucket = config.S3_BUCKET
        else:
            self._run_dir = (Path(config.LOG_DIR) / model / dataset / run_id)
            self._run_dir.mkdir(parents=True, exist_ok=True)

        # start background writer thread
        self._thread = threading.Thread(target=self._writer, daemon=True)
        self._thread.start()

    # ── public interface ───────────────────────────────────────────────────────

    def log(self, event_type: str, payload: dict = None):
        """
        Queue an event for async S3 write. Never blocks the caller.
        payload is merged with standard fields (event_type, run_id, timestamp).
        """
        payload = payload or {}
        with self._seq_lock:
            seq = self._seq
            self._seq += 1
        event   = {
            "event_type": event_type,
            "run_id":     self.run_id,
            "model":      self.model,
            "dataset":    self.dataset,
            "timestamp":  datetime.now(timezone.utc).isoformat(),
            "seq":        seq,
            **payload,
        }
        _console_print(event_type, self.run_id, payload, self._last_event_type)
        self._last_event_type = event_type
        self._queue.put(event)

    def flush(self):
        """Block until all queued events have been written."""
        self._queue.join()

    def close(self):
        """Flush remaining events then stop the background thread."""
        self.flush()
        self._stop_event.set()

    # ── background writer ──────────────────────────────────────────────────────

    def _writer(self):
        while not self._stop_event.is_set() or not self._queue.empty():
            try:
                event = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                if self._backend == "s3":
                    self._write_s3(event)
                else:
                    self._write_file(event)
            except Exception:
                self._write_local(event)
            finally:
                self._queue.task_done()

    @staticmethod
    def _filename(event: dict) -> str:
        ts         = event["timestamp"].replace(":", "-").replace(".", "-")
        event_slug = event["event_type"].replace(".", "_")
        seq        = event.get("seq", 0)
        return f"{seq:06d}_{ts}_{event_slug}.json"

    def _write_file(self, event: dict):
        """Local backend: one JSON file per event (same layout as S3 keys)."""
        path = self._run_dir / self._filename(event)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(event, f, indent=2, default=str)

    def _write_s3(self, event: dict):
        key = (f"logs/{self.model}/{self.dataset}/{self.run_id}/"
               f"{self._filename(event)}")
        self._s3.put_object(
            Bucket      = self._bucket,
            Key         = key,
            Body        = json.dumps(event, indent=2).encode("utf-8"),
            ContentType = "application/json",
        )

    def _write_local(self, event: dict):
        """Fallback: append to a .jsonl file if the primary write fails."""
        self._local_fallback.parent.mkdir(parents=True, exist_ok=True)
        with open(self._local_fallback, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, default=str) + "\n")