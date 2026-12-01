"""
tests/test_inference.py
Integration tests for evaluation/inference.py.

Runs on the files backend in a temporary folder (no Postgres / MinIO, nothing
written to the real results). Needs the cached DBLP dataset. Inference budgets
are shrunk (20 latency passes, 0.5 s minimum session) so the tests stay fast.
"""

import uuid

import pytest
import torch

import config
import db
from models.gcn import GCN
from training.trainer import train_model
from evaluation.inference import run_inference
from datasets.loader import load
from datasets.homogeneous import to_homogeneous_input

HP = {"lr": 0.01, "hidden_dim": 8, "num_layers": 2, "dropout": 0.5,
      "max_epochs": 3, "patience": 3, "min_epochs": 1}
N_LATENCY    = 20
MIN_DURATION = 0.5


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory):
    """One tiny completed training run + checkpoint, shared by all tests.
    All storage goes to a temporary DATA_ROOT on the files backend."""
    root = tmp_path_factory.mktemp("inference")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(config, "DB_BACKEND", "files")
        mp.setattr(config, "LOG_BACKEND", "local")
        mp.setattr(config, "RESULTS_DIR", str(root / "results"))
        mp.setattr(config, "LOG_DIR", str(root / "logs"))
        mp.setattr(config, "CHECKPOINT_DIR", str(root / "checkpoints"))
        mp.setattr(config, "INFERENCE_RUNS", N_LATENCY)
        mp.setattr(config, "INFERENCE_MIN_DURATION_S", MIN_DURATION)

        run_id = db.create_training_run(model="gcn", dataset="dblp",
                                        search_strategy="grid", seed=42,
                                        hyperparams=HP)
        db.update_training_status(run_id, "running")

        data  = to_homogeneous_input(load("dblp"))
        model = GCN(in_dim=data["d_max"], hidden_dim=HP["hidden_dim"],
                    out_dim=data["num_classes"], num_layers=HP["num_layers"],
                    dropout=HP["dropout"])
        metrics = train_model(model, data, hyperparams=HP, run_id=run_id)
        db.store_training_metrics(run_id, metrics)
        db.update_training_status(run_id, "completed")

        yield run_id


def test_inference_completes(trained_run):
    row = db.get_inference_run(run_inference(trained_run))
    assert row["status"] == "completed"
    assert str(row["training_run_id"]) == trained_run


def test_latency_metrics_stored(trained_run):
    row = db.get_inference_run(run_inference(trained_run))
    assert row["latency_p50_ms"] > 0
    assert row["latency_p95_ms"] >= row["latency_p50_ms"]
    assert row["latency_mean_ms"] > 0
    assert row["throughput_nodes_per_s"] > 0


def test_raw_latencies_capped_at_inference_runs(trained_run):
    """Latency statistics always use exactly INFERENCE_RUNS passes,
    however many extra passes the energy window needed."""
    row = db.get_inference_run(run_inference(trained_run))
    assert isinstance(row["raw_latencies_ms"], list)
    assert len(row["raw_latencies_ms"]) == N_LATENCY
    assert all(x > 0 for x in row["raw_latencies_ms"])


def test_session_lasts_minimum_duration(trained_run):
    """The energy window must cover at least INFERENCE_MIN_DURATION_S."""
    row = db.get_inference_run(run_inference(trained_run))
    assert row["wall_time_s"] >= MIN_DURATION
    assert row["energy_passes"] >= N_LATENCY


def test_energy_per_pass_consistent(trained_run):
    row = db.get_inference_run(run_inference(trained_run))
    assert row["energy_method"] in ("counter", "sampled", "unavailable")
    if row["energy_wh"] is None:
        assert row["energy_per_pass_wh"] is None
    else:
        assert row["energy_per_pass_wh"] == pytest.approx(
            row["energy_wh"] / row["energy_passes"], rel=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_energy_measured_on_gpu(trained_run):
    row = db.get_inference_run(run_inference(trained_run))
    assert row["energy_wh"] > 0
    assert row["energy_per_pass_wh"] > 0


def test_multiple_inference_sessions_per_model(trained_run):
    inf1 = run_inference(trained_run)
    inf2 = run_inference(trained_run)
    ids = {str(r["inference_id"]) for r in db.query_inference_runs(
        training_run_id=trained_run, status="completed")}
    assert {inf1, inf2}.issubset(ids)


def test_missing_training_run_raises(trained_run):
    with pytest.raises(ValueError):
        run_inference(str(uuid.uuid4()))


def test_incomplete_training_run_raises(trained_run):
    run_id = db.create_training_run(model="gcn", dataset="dblp",
                                    search_strategy="grid", seed=99)
    with pytest.raises(ValueError, match="status"):
        run_inference(run_id)                        # still 'pending'


def test_missing_checkpoint_raises(trained_run):
    """Completed run but no checkpoint file -> FileNotFoundError."""
    run_id = db.create_training_run(model="gcn", dataset="dblp",
                                    search_strategy="grid", seed=100,
                                    hyperparams=HP)
    db.update_training_status(run_id, "completed")
    with pytest.raises(FileNotFoundError):
        run_inference(run_id)