"""
tests/test_db.py
Integration tests for db.py — requires a running PostgreSQL instance.

Covers both the training and inference tables. Each test cleans up the
rows it creates (deleting a training row cascades to its inference rows).
"""

import pytest

pytestmark = pytest.mark.postgres   # whole file needs Postgres

import uuid

import pytest

import config
import db


@pytest.fixture(autouse=True)
def postgres_backend(monkeypatch):
    """These tests exercise the Postgres backend regardless of .env."""
    monkeypatch.setattr(config, "DB_BACKEND", "postgres")


@pytest.fixture(scope="module", autouse=True)
def ensure_schema():
    db._pg_create_schema()


@pytest.fixture
def created_training_ids():
    """Track training run_ids; deleting them cascades to inference rows."""
    ids = []
    yield ids
    if ids:
        with db.get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM training WHERE run_id = ANY(%s::uuid[])",
                    (ids,),
                )


def _make_training(created_training_ids, **overrides):
    kwargs = dict(model="gcn", dataset="dblp", search_strategy="grid", seed=42)
    kwargs.update(overrides)
    run_id = db.create_training_run(**kwargs)
    created_training_ids.append(run_id)
    return run_id


# ── training table ─────────────────────────────────────────────────────────────

def test_create_training_returns_uuid(created_training_ids):
    run_id = _make_training(created_training_ids, hyperparams={"lr": 0.01})
    assert isinstance(run_id, str)
    assert len(run_id) == 36


def test_new_training_is_pending(created_training_ids):
    run_id = _make_training(created_training_ids)
    assert db.get_training_run(run_id)["status"] == "pending"


def test_training_status_updates(created_training_ids):
    run_id = _make_training(created_training_ids)
    db.update_training_status(run_id, "running")
    assert db.get_training_run(run_id)["status"] == "running"
    db.update_training_status(run_id, "completed")
    assert db.get_training_run(run_id)["status"] == "completed"


def test_training_failed_with_error(created_training_ids):
    run_id = _make_training(created_training_ids, model="hgt", dataset="imdb")
    db.update_training_status(run_id, "failed", error_message="CUDA out of memory")
    row = db.get_training_run(run_id)
    assert row["status"] == "failed"
    assert row["error_message"] == "CUDA out of memory"


def test_store_training_metrics(created_training_ids):
    run_id = _make_training(created_training_ids)
    db.store_training_metrics(run_id, {
        "accuracy":      0.912,
        "macro_f1":      0.905,
        "energy_wh":     0.82,
        "num_params":    256810,
        "train_val_gap": -0.17,
    })
    row = db.get_training_run(run_id)
    assert row["accuracy"] == 0.912
    assert row["num_params"] == 256810
    assert row["train_val_gap"] == -0.17


def test_store_search_cost_metrics(created_training_ids):
    run_id = _make_training(created_training_ids)
    db.store_training_metrics(run_id, {
        "search_total_energy_wh": 2.45,
        "search_total_time_s":    340.5,
        "search_n_trials":        48,
    })
    row = db.get_training_run(run_id)
    assert row["search_total_energy_wh"] == 2.45
    assert row["search_n_trials"] == 48


def test_training_metrics_ignore_unknown_keys(created_training_ids):
    run_id = _make_training(created_training_ids)
    db.store_training_metrics(run_id, {
        "accuracy":       0.9,
        "not_a_real_col": "ignored",
    })
    row = db.get_training_run(run_id)
    assert row["accuracy"] == 0.9
    assert "not_a_real_col" not in row


def test_set_winning_hyperparams(created_training_ids):
    run_id = _make_training(created_training_ids)  # created without hyperparams
    db.set_training_hyperparams(run_id, {"lr": 0.001, "hidden_dim": 128})
    row = db.get_training_run(run_id)
    assert row["hyperparams"]["lr"] == 0.001
    assert row["hyperparams"]["hidden_dim"] == 128


def test_ablation_training_run(created_training_ids):
    run_id = _make_training(
        created_training_ids,
        ablation={"type": "remove_edge", "target": "author__paper"},
    )
    row = db.get_training_run(run_id)
    assert row["ablation"]["type"] == "remove_edge"
    ablation_runs = db.query_training_runs(ablation_only=True)
    assert any(r["run_id"] == run_id for r in ablation_runs)


def test_environment_defaults_to_config(created_training_ids):
    run_id = _make_training(created_training_ids)
    assert db.get_training_run(run_id)["environment"] == config.ENV_LABEL


def test_environment_explicit_and_queryable(created_training_ids):
    run_id = _make_training(created_training_ids, environment="vsc5")
    assert db.get_training_run(run_id)["environment"] == "vsc5"
    results = db.query_training_runs(environment="vsc5")
    assert any(r["run_id"] == run_id for r in results)


def test_query_training_filters(created_training_ids):
    run_id = _make_training(created_training_ids,
                            model="graphsage", dataset="acm",
                            search_strategy="random", seed=123)
    db.update_training_status(run_id, "completed")

    results = db.query_training_runs(model="graphsage", dataset="acm",
                                     status="completed", seed=123)
    assert any(r["run_id"] == run_id for r in results)
    other = db.query_training_runs(model="graphsage", dataset="dblp")
    assert all(r["run_id"] != run_id for r in other)


def test_get_nonexistent_training_returns_none():
    assert db.get_training_run(str(uuid.uuid4())) is None


# ── inference table ────────────────────────────────────────────────────────────

def test_create_inference_linked(created_training_ids):
    run_id = _make_training(created_training_ids)
    inf_id = db.create_inference_run(training_run_id=run_id)
    row = db.get_inference_run(inf_id)
    assert row is not None
    assert str(row["training_run_id"]) == run_id
    assert row["status"] == "pending"


def test_store_inference_metrics(created_training_ids):
    run_id = _make_training(created_training_ids)
    inf_id = db.create_inference_run(training_run_id=run_id)

    db.store_inference_metrics(inf_id, {
        "throughput_nodes_per_s": 15000.0,
        "latency_p50_ms":         2.3,
        "latency_p95_ms":         4.1,
        "latency_mean_ms":        2.6,
        "raw_latencies_ms":       [2.1, 2.3, 2.2, 2.5, 4.0, 2.3, 2.4, 2.2, 2.6, 3.9],
        "energy_wh":              0.0004,
    })
    row = db.get_inference_run(inf_id)
    assert row["throughput_nodes_per_s"] == 15000.0
    assert row["latency_p50_ms"] == 2.3
    assert row["raw_latencies_ms"] == [2.1, 2.3, 2.2, 2.5, 4.0, 2.3, 2.4, 2.2, 2.6, 3.9]


def test_inference_status_updates(created_training_ids):
    run_id = _make_training(created_training_ids)
    inf_id = db.create_inference_run(training_run_id=run_id)
    db.update_inference_status(inf_id, "completed")
    assert db.get_inference_run(inf_id)["status"] == "completed"


def test_inference_environment_can_differ(created_training_ids):
    """Model trained on vsc5, inference measured locally — envs independent."""
    run_id = _make_training(created_training_ids, environment="vsc5")
    inf_id = db.create_inference_run(training_run_id=run_id, environment="local")
    assert db.get_inference_run(inf_id)["environment"] == "local"


def test_query_inference_by_training_run(created_training_ids):
    run_id = _make_training(created_training_ids)
    inf1 = db.create_inference_run(training_run_id=run_id)
    inf2 = db.create_inference_run(training_run_id=run_id)

    results = db.query_inference_runs(training_run_id=run_id)
    found_ids = {r["inference_id"] for r in results}
    assert uuid.UUID(inf1) in {uuid.UUID(str(i)) for i in found_ids} or inf1 in {str(i) for i in found_ids}
    assert len(results) >= 2


def test_delete_training_cascades_to_inference(created_training_ids):
    """Deleting a training row should remove its inference rows too."""
    run_id = db.create_training_run(model="gcn", dataset="dblp",
                                    search_strategy="grid", seed=42)
    inf_id = db.create_inference_run(training_run_id=run_id)

    # delete the training row directly (not via fixture)
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM training WHERE run_id = %s", (run_id,))

    assert db.get_training_run(run_id) is None
    assert db.get_inference_run(inf_id) is None


def test_inference_requires_valid_training_run():
    """FK constraint: inference must reference an existing training run."""
    import psycopg2
    with pytest.raises(psycopg2.errors.ForeignKeyViolation):
        db.create_inference_run(training_run_id=str(uuid.uuid4()))