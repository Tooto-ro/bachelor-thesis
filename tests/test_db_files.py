"""
tests/test_db_files.py
Tests for the files backend of db.py (the cluster storage path).
Writes to a temporary RESULTS_DIR — no Postgres needed.
"""

import json
import uuid

import numpy as np
import pytest

import config
import db


@pytest.fixture(autouse=True)
def files_backend(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DB_BACKEND", "files")
    monkeypatch.setattr(config, "RESULTS_DIR", str(tmp_path))
    return tmp_path


def _make(**overrides):
    kwargs = dict(model="gcn", dataset="dblp", search_strategy="grid", seed=42)
    kwargs.update(overrides)
    return db.create_training_run(**kwargs)


def test_create_writes_one_file(files_backend):
    run_id = _make()
    assert (files_backend / "training" / f"{run_id}.json").exists()
    assert len(run_id) == 36


def test_new_run_is_pending_with_env():
    row = db.get_training_run(_make())
    assert row["status"] == "pending"
    assert row["environment"] == config.ENV_LABEL


def test_file_has_all_columns(files_backend):
    run_id = _make()
    rec = json.loads((files_backend / "training" / f"{run_id}.json")
                     .read_text(encoding="utf-8"))
    assert set(rec) == set(db.TRAINING_FIELDS)


def test_status_and_error():
    run_id = _make()
    db.update_training_status(run_id, "failed", error_message="OOM")
    row = db.get_training_run(run_id)
    assert row["status"] == "failed"
    assert row["error_message"] == "OOM"


def test_metrics_allowlist_and_numpy():
    run_id = _make()
    db.store_training_metrics(run_id, {
        "accuracy":   np.float64(0.91),      # numpy scalars must serialize
        "num_params": np.int64(1234),
        "junk":       "ignored",
    })
    row = db.get_training_run(run_id)
    assert row["accuracy"] == pytest.approx(0.91)
    assert row["num_params"] == 1234
    assert "junk" not in row


def test_set_hyperparams():
    run_id = _make()
    db.set_training_hyperparams(run_id, {"lr": 0.001, "hidden_dim": 64})
    assert db.get_training_run(run_id)["hyperparams"]["hidden_dim"] == 64


def test_query_filters_and_order():
    a = _make(model="gcn", seed=42)
    b = _make(model="gcn", seed=123)
    _make(model="rgcn", seed=42)
    rows = db.query_training_runs(model="gcn")
    assert {r["run_id"] for r in rows} == {a, b}
    assert rows[0]["created_at"] >= rows[1]["created_at"]   # newest first
    assert [r["run_id"] for r in db.query_training_runs(seed=123)] == [b]


def test_ablation_only_and_equality():
    spec = {"type": "sparsify", "arg": "0.5"}
    run_id = _make(ablation=spec)
    _make()
    rows = db.query_training_runs(ablation_only=True)
    assert [r["run_id"] for r in rows] == [run_id]
    assert rows[0]["ablation"] == spec


def test_get_missing_returns_none():
    assert db.get_training_run(str(uuid.uuid4())) is None


def test_inference_linked_and_queryable():
    run_id = _make()
    inf_id = db.create_inference_run(training_run_id=run_id)
    db.store_inference_metrics(inf_id, {"raw_latencies_ms": [1.0, 2.0],
                                        "latency_p50_ms": 1.5})
    db.update_inference_status(inf_id, "completed")
    rows = db.query_inference_runs(training_run_id=run_id, status="completed")
    assert rows[0]["inference_id"] == inf_id
    assert rows[0]["raw_latencies_ms"] == [1.0, 2.0]


def test_inference_requires_existing_training():
    """Mirrors the Postgres foreign-key constraint."""
    with pytest.raises(ValueError):
        db.create_inference_run(training_run_id=str(uuid.uuid4()))


def test_no_temp_files_left(files_backend):
    run_id = _make()
    db.store_training_metrics(run_id, {"accuracy": 0.5})
    assert list(files_backend.rglob("*.tmp")) == []