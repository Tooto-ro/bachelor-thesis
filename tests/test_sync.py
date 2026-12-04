"""
tests/test_sync.py
Tests for sync.py — result files (files backend) upserted into Postgres.
Requires a running PostgreSQL. Cleans up the rows it creates.
"""

import pytest

pytestmark = pytest.mark.postgres   # whole file needs Postgres

import pytest

import config
import db
from sync import sync


@pytest.fixture
def cluster_results(monkeypatch, tmp_path):
    """Write records with the files backend, as a cluster job would."""
    monkeypatch.setattr(config, "DB_BACKEND", "files")
    monkeypatch.setattr(config, "RESULTS_DIR", str(tmp_path))

    run_id = db.create_training_run(model="gcn", dataset="dblp",
                                    search_strategy="grid", seed=42,
                                    environment="vsc5",
                                    ablation={"type": "sparsify", "arg": "0.5"})
    db.set_training_hyperparams(run_id, {"lr": 0.001})
    db.store_training_metrics(run_id, {"accuracy": 0.9, "energy_wh": 0.1})
    db.update_training_status(run_id, "completed")

    inf_id = db.create_inference_run(training_run_id=run_id,
                                     environment="vsc5")
    db.store_inference_metrics(inf_id, {"raw_latencies_ms": [1.0, 2.0],
                                        "latency_p50_ms": 1.5})
    db.update_inference_status(inf_id, "completed")

    monkeypatch.setattr(config, "DB_BACKEND", "postgres")
    yield tmp_path, run_id, inf_id

    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM training WHERE run_id = %s", (run_id,))


def test_sync_loads_both_tables(cluster_results):
    folder, run_id, inf_id = cluster_results
    counts = sync(str(folder))
    assert counts["training"] == 1 and counts["inference"] == 1

    row = db.get_training_run(run_id)
    assert row["status"] == "completed"
    assert row["environment"] == "vsc5"
    assert row["hyperparams"] == {"lr": 0.001}
    assert row["ablation"] == {"type": "sparsify", "arg": "0.5"}
    assert row["accuracy"] == 0.9

    inf = db.get_inference_run(inf_id)
    assert str(inf["training_run_id"]) == run_id
    assert inf["raw_latencies_ms"] == [1.0, 2.0]


def test_sync_is_idempotent(cluster_results):
    folder, run_id, _ = cluster_results
    sync(str(folder))
    sync(str(folder))
    rows = [r for r in db.query_training_runs(model="gcn", dataset="dblp")
            if str(r["run_id"]) == run_id]
    assert len(rows) == 1


def test_sync_skips_orphan_inference(cluster_results):
    folder, run_id, _ = cluster_results
    (folder / "training" / f"{run_id}.json").unlink()   # orphan the inference
    counts = sync(str(folder))
    assert counts["inference_skipped"] == 1