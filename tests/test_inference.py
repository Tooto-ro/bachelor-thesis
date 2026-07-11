"""
tests/test_inference.py
Integration tests for evaluation/inference.py.

Requires: PostgreSQL + MinIO running, DBLP cached locally.

Creates one real (tiny) trained GCN via the search machinery's building
blocks — a direct train_model call — then measures inference on it.
"""

from pathlib import Path

import pytest

import config
import db
from models.gcn import GCN
from training.trainer import train_model
from evaluation.inference import run_inference
from datasets.loader import load
from datasets.homogeneous import to_homogeneous_input

HP = {"lr": 0.01, "hidden_dim": 8, "num_layers": 2, "dropout": 0.5,
      "max_epochs": 3, "patience": 3, "min_epochs": 1}


@pytest.fixture(scope="module")
def trained_run():
    """One tiny completed training run + checkpoint, shared by all tests."""
    db.create_schema()

    run_id = db.create_training_run(model="gcn", dataset="dblp",
                                    search_strategy="grid", seed=42,
                                    hyperparams=HP)
    db.update_training_status(run_id, "running")

    result = load("dblp")
    data   = to_homogeneous_input(result)
    model  = GCN(in_dim=data["d_max"], hidden_dim=HP["hidden_dim"],
                 out_dim=data["num_classes"], num_layers=HP["num_layers"],
                 dropout=HP["dropout"])
    metrics = train_model(model, data, hyperparams=HP, run_id=run_id)
    db.store_training_metrics(run_id, metrics)
    db.update_training_status(run_id, "completed")

    yield run_id

    # teardown: row (cascades to inference rows) + checkpoint
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM training WHERE run_id = %s", (run_id,))
    ckpt = Path(config.CHECKPOINT_DIR) / f"{run_id}.pt"
    if ckpt.exists():
        ckpt.unlink()


def test_inference_completes(trained_run):
    inf_id = run_inference(trained_run)
    row = db.get_inference_run(inf_id)
    assert row["status"] == "completed"
    assert str(row["training_run_id"]) == trained_run


def test_inference_metrics_stored(trained_run):
    inf_id = run_inference(trained_run)
    row = db.get_inference_run(inf_id)

    assert row["latency_p50_ms"] > 0
    assert row["latency_p95_ms"] >= row["latency_p50_ms"]
    assert row["latency_mean_ms"] > 0
    assert row["throughput_nodes_per_s"] > 0
    assert row["energy_wh"] is not None
    assert row["wall_time_s"] > 0


def test_raw_latencies_match_inference_runs(trained_run):
    inf_id = run_inference(trained_run)
    row = db.get_inference_run(inf_id)
    assert isinstance(row["raw_latencies_ms"], list)
    assert len(row["raw_latencies_ms"]) == config.INFERENCE_RUNS
    assert all(x > 0 for x in row["raw_latencies_ms"])


def test_multiple_inference_sessions_per_model(trained_run):
    """The same trained model can be measured repeatedly (e.g. per env)."""
    inf1 = run_inference(trained_run)
    inf2 = run_inference(trained_run)
    rows = db.query_inference_runs(training_run_id=trained_run,
                                   status="completed")
    ids = {str(r["inference_id"]) for r in rows}
    assert {inf1, inf2}.issubset(ids)


def test_missing_training_run_raises():
    import uuid
    with pytest.raises(ValueError):
        run_inference(str(uuid.uuid4()))


def test_incomplete_training_run_raises(trained_run):
    run_id = db.create_training_run(model="gcn", dataset="dblp",
                                    search_strategy="grid", seed=99)
    try:
        with pytest.raises(ValueError, match="status"):
            run_inference(run_id)     # still 'pending'
    finally:
        with db.get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM training WHERE run_id = %s", (run_id,))


def test_missing_checkpoint_marks_failed(trained_run):
    """Completed run but checkpoint file gone -> FileNotFoundError."""
    run_id = db.create_training_run(model="gcn", dataset="dblp",
                                    search_strategy="grid", seed=100,
                                    hyperparams=HP)
    db.update_training_status(run_id, "completed")   # but no checkpoint saved
    try:
        with pytest.raises(FileNotFoundError):
            run_inference(run_id)
    finally:
        with db.get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM training WHERE run_id = %s", (run_id,))