"""
tests/test_db.py
Integration tests for db.py — requires a running PostgreSQL instance.

Each test creates its own run rows and cleans them up afterward via the
`created_run_ids` fixture, so the database is left untouched.
"""

import pytest

import db


@pytest.fixture(scope="module", autouse=True)
def ensure_schema():
    """Make sure the runs table exists before any test runs."""
    db.create_schema()


@pytest.fixture
def created_run_ids():
    """Track run_ids created during a test and delete them afterward."""
    ids = []
    yield ids
    # teardown — remove all rows created during the test
    if ids:
        with db.get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM runs WHERE run_id = ANY(%s::uuid[])",
                    (ids,),
                )


def test_create_run_returns_uuid(created_run_ids):
    run_id = db.create_run(
        model="gcn", dataset="dblp", search_strategy="grid",
        seed=42, phase="training",
        hyperparams={"lr": 0.01},
    )
    created_run_ids.append(run_id)
    assert isinstance(run_id, str)
    assert len(run_id) == 36  # uuid format


def test_new_run_is_pending(created_run_ids):
    run_id = db.create_run(
        model="gcn", dataset="dblp", search_strategy="grid",
        seed=42, phase="training",
    )
    created_run_ids.append(run_id)
    row = db.get_run(run_id)
    assert row["status"] == "pending"


def test_update_status(created_run_ids):
    run_id = db.create_run(
        model="gcn", dataset="dblp", search_strategy="grid",
        seed=42, phase="training",
    )
    created_run_ids.append(run_id)

    db.update_status(run_id, "running")
    assert db.get_run(run_id)["status"] == "running"

    db.update_status(run_id, "completed")
    assert db.get_run(run_id)["status"] == "completed"


def test_failed_status_with_error(created_run_ids):
    run_id = db.create_run(
        model="rgat", dataset="ogb-mag", search_strategy="grid",
        seed=42, phase="training",
    )
    created_run_ids.append(run_id)

    db.update_status(run_id, "failed", error_message="CUDA out of memory")
    row = db.get_run(run_id)
    assert row["status"] == "failed"
    assert row["error_message"] == "CUDA out of memory"


def test_store_metrics(created_run_ids):
    run_id = db.create_run(
        model="gcn", dataset="dblp", search_strategy="grid",
        seed=42, phase="training",
    )
    created_run_ids.append(run_id)

    db.store_metrics(run_id, {
        "accuracy":     0.912,
        "macro_f1":     0.905,
        "energy_wh":    0.82,
        "num_params":   256810,
    })
    row = db.get_run(run_id)
    assert row["accuracy"] == 0.912
    assert row["num_params"] == 256810


def test_store_metrics_ignores_unknown_keys(created_run_ids):
    run_id = db.create_run(
        model="gcn", dataset="dblp", search_strategy="grid",
        seed=42, phase="training",
    )
    created_run_ids.append(run_id)

    # unknown key should be silently ignored, not raise
    db.store_metrics(run_id, {
        "accuracy":        0.9,
        "not_a_real_col":  "should be ignored",
    })
    row = db.get_run(run_id)
    assert row["accuracy"] == 0.9
    assert "not_a_real_col" not in row


def test_store_new_metric_columns(created_run_ids):
    """train_val_gap and inference metrics should store correctly."""
    run_id = db.create_run(
        model="gcn", dataset="dblp", search_strategy="grid",
        seed=42, phase="inference",
    )
    created_run_ids.append(run_id)

    db.store_metrics(run_id, {
        "train_val_gap":          -0.17,
        "throughput_nodes_per_s": 15000.0,
        "latency_p50_ms":         2.3,
        "latency_p95_ms":         4.1,
    })
    row = db.get_run(run_id)
    assert row["train_val_gap"] == -0.17
    assert row["throughput_nodes_per_s"] == 15000.0
    assert row["latency_p50_ms"] == 2.3
    assert row["latency_p95_ms"] == 4.1


def test_ablation_run(created_run_ids):
    run_id = db.create_run(
        model="gcn", dataset="dblp", search_strategy="grid",
        seed=42, phase="training",
        ablation={"type": "remove_edge", "target": "author__paper"},
    )
    created_run_ids.append(run_id)

    row = db.get_run(run_id)
    assert row["ablation"] is not None
    assert row["ablation"]["type"] == "remove_edge"

    # appears in ablation_only query
    ablation_runs = db.query_runs(ablation_only=True)
    assert any(r["run_id"] == run_id for r in ablation_runs)


def test_normal_run_has_null_ablation(created_run_ids):
    run_id = db.create_run(
        model="gcn", dataset="dblp", search_strategy="grid",
        seed=42, phase="training",
    )
    created_run_ids.append(run_id)
    row = db.get_run(run_id)
    assert row["ablation"] is None


def test_environment_defaults_to_config(created_run_ids):
    """When not passed, environment should default to config.ENV_LABEL."""
    import config
    run_id = db.create_run(
        model="gcn", dataset="dblp", search_strategy="grid",
        seed=42, phase="training",
    )
    created_run_ids.append(run_id)
    row = db.get_run(run_id)
    assert row["environment"] == config.ENV_LABEL


def test_environment_explicit_and_queryable(created_run_ids):
    run_id = db.create_run(
        model="gcn", dataset="dblp", search_strategy="grid",
        seed=42, phase="training", environment="vsc5",
    )
    created_run_ids.append(run_id)

    row = db.get_run(run_id)
    assert row["environment"] == "vsc5"

    # filterable via query_runs
    results = db.query_runs(environment="vsc5")
    assert any(r["run_id"] == run_id for r in results)
    # should not appear when filtering a different environment
    other = db.query_runs(environment="local")
    assert all(r["run_id"] != run_id for r in other)


def test_query_runs_filters(created_run_ids):
    run_id = db.create_run(
        model="graphsage", dataset="acm", search_strategy="random",
        seed=123, phase="training",
    )
    created_run_ids.append(run_id)
    db.update_status(run_id, "completed")

    results = db.query_runs(model="graphsage", dataset="acm", status="completed")
    assert any(r["run_id"] == run_id for r in results)
    # filter that shouldn't match
    none_results = db.query_runs(model="graphsage", dataset="dblp")
    assert all(r["run_id"] != run_id for r in none_results)


def test_get_nonexistent_run_returns_none():
    import uuid
    fake_id = str(uuid.uuid4())
    assert db.get_run(fake_id) is None


def test_optuna_storage_string():
    import config
    assert db.get_optuna_storage() == config.DATABASE_URL