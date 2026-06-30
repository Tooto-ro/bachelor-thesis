"""
logger.py — Structured event logger with S3 (MinIO) backend and local fallback.

One Logger instance per run. Events are written to S3 asynchronously via a
background thread so the training loop is never blocked.

S3 key structure:
    logs/{model}/{dataset}/{run_id}/{timestamp}_{event_type}.json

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

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv

load_dotenv()
import config

# ── console formatting ─────────────────────────────────────────────────────────

# event types that trigger a separator line before printing
SEPARATOR_EVENTS = {
    "run.started",
    "run.completed",
    "run.failed",
    "inference.started",
    "inference.completed",
    "inference.failed",
    "ablation.started",
    "ablation.completed",
    "search.trial",
}

SEPARATOR = "-" * 60


def _format_payload(event_type, payload):
    """Build a clean one-line summary of the most relevant payload fields."""
    p = payload

    if event_type == "run.started":
        return f"{p.get('model')} on {p.get('dataset')} | seed={p.get('seed')} | strategy={p.get('search_strategy')}"

    if event_type == "epoch.completed":
        return (f"epoch={p.get('epoch'):<4} "
                f"loss={p.get('loss', 0):.4f}  "
                f"val_loss={p.get('val_loss', 0):.4f}  "
                f"val_acc={p.get('val_acc', 0):.4f}")

    if event_type == "run.completed":
        return (f"accuracy={p.get('accuracy', 0):.4f}  "
                f"macro_f1={p.get('macro_f1', 0):.4f}  "
                f"energy_wh={p.get('energy_wh', 0):.4f}")

    if event_type == "run.failed":
        return p.get("error", "unknown error")

    if event_type == "inference.started":
        return f"pass {p.get('pass_num')} of {p.get('total_passes')}"

    if event_type == "inference.completed":
        return (f"avg_time={p.get('avg_wall_time_s', 0):.3f}s  "
                f"energy_wh={p.get('energy_wh', 0):.4f}")

    if event_type == "inference.failed":
        return p.get("error", "unknown error")

    if event_type == "search.trial":
        return (f"trial={p.get('trial_num')}  "
                f"val_acc={p.get('val_acc', 0):.4f}  "
                f"params={p.get('params', {})}")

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

        # s3 client
        self._s3 = boto3.client(
            "s3",
            endpoint_url         = config.S3_ENDPOINT_URL,
            aws_access_key_id    = os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key= os.getenv("AWS_SECRET_ACCESS_KEY"),
            region_name          = config.AWS_REGION,
        )
        self._bucket = config.S3_BUCKET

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
        """Block until all queued events have been written to S3."""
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
                self._write_s3(event)
            except Exception:
                self._write_local(event)
            finally:
                self._queue.task_done()

    def _write_s3(self, event: dict):
        ts         = event["timestamp"].replace(":", "-").replace(".", "-")
        event_slug = event["event_type"].replace(".", "_")
        seq        = event.get("seq", 0)
        key        = f"logs/{self.model}/{self.dataset}/{self.run_id}/{seq:06d}_{ts}_{event_slug}.json"
        self._s3.put_object(
            Bucket      = self._bucket,
            Key         = key,
            Body        = json.dumps(event, indent=2).encode("utf-8"),
            ContentType = "application/json",
        )

    def _write_local(self, event: dict):
        """Fallback: append to a local .jsonl file if S3 is unreachable."""
        self._local_fallback.parent.mkdir(parents=True, exist_ok=True)
        with open(self._local_fallback, "a") as f:
            f.write(json.dumps(event) + "\n")