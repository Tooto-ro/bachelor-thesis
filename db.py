"""
db.py — PostgreSQL interface for experiment runs.

All other modules interact with the database through this file only.
Nothing else should import psycopg2 or sqlalchemy directly.

Table: runs
    One row per training or inference run.
    Ablation runs are normal runs with the ablation column populated.

Usage:
    run_id = create_run(model="gcn", dataset="dblp", ...)
    update_status(run_id, "running")
    store_metrics(run_id, {...})
    update_status(run_id, "completed")
"""

import uuid
import json
import traceback
from datetime import datetime, timezone
from contextlib import contextmanager
import psycopg2
import psycopg2.extras
from psycopg2.extras import RealDictCursor
import config

# allowed metric keys
# store_metrics() only writes keys in this set — anything else is silently ignored.
# callers pass raw profiler/eval dicts without pre-filtering.
METRIC_COLUMNS = {
    # performance
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "roc_auc",
    "convergence_epoch",
    "train_val_gap",
    # resource
    "wall_time_s",
    "time_per_epoch_s",
    "peak_vram_mb",
    "avg_gpu_pct",
    "avg_power_w",
    "energy_wh",
    "co2_grams",
    "num_params",
    # inference
    "throughput_nodes_per_s",
    "latency_p50_ms",
    "latency_p95_ms",
}

# connection
@contextmanager
def get_conn():
    """Yield a psycopg2 connection, commit on success, rollback on error."""
    conn = psycopg2.connect(config.DATABASE_URL)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

# execution time, runtime, focus on basic
# schema
CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    -- identity
    run_id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    model           TEXT NOT NULL,
    dataset         TEXT NOT NULL,
    search_strategy TEXT NOT NULL,
    seed            INTEGER NOT NULL,
    phase           TEXT NOT NULL CHECK (phase IN ('training', 'inference')),
    environment     TEXT NOT NULL,
    hyperparams     JSONB,
    ablation        JSONB,

    -- status
    status          TEXT NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending', 'running', 'completed', 'failed')),
    error_message   TEXT,

    -- performance metrics
    accuracy            DOUBLE PRECISION,
    macro_f1            DOUBLE PRECISION,
    weighted_f1         DOUBLE PRECISION,
    roc_auc             DOUBLE PRECISION,
    convergence_epoch   INTEGER,
    train_val_gap       DOUBLE PRECISION,

    -- resource metrics
    wall_time_s         DOUBLE PRECISION,
    time_per_epoch_s    DOUBLE PRECISION,
    peak_vram_mb        DOUBLE PRECISION,
    avg_gpu_pct         DOUBLE PRECISION,
    avg_power_w         DOUBLE PRECISION,
    energy_wh           DOUBLE PRECISION,
    co2_grams           DOUBLE PRECISION,
    num_params          BIGINT,

    -- inference metrics
    throughput_nodes_per_s  DOUBLE PRECISION,
    latency_p50_ms          DOUBLE PRECISION,
    latency_p95_ms          DOUBLE PRECISION,

    -- timestamps
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- auto-update updated_at on every row change
CREATE OR REPLACE FUNCTION update_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS runs_updated_at ON runs;
CREATE TRIGGER runs_updated_at
    BEFORE UPDATE ON runs
    FOR EACH ROW EXECUTE FUNCTION update_updated_at();
"""


def create_schema():
    """Create the runs table and triggers if they don't exist."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(CREATE_TABLE_SQL)
    print("Schema ready.")


# run lifecycle
def create_run(
    model: str,
    dataset: str,
    search_strategy: str,
    seed: int,
    phase: str,
    hyperparams: dict = None,
    ablation: dict = None,
    environment: str = None,
) -> str:
    """
    Insert a new run row with status='pending'.
    Returns the run_id (UUID string).

    environment defaults to config.ENV_LABEL (the machine this runs on),
    so callers rarely need to pass it explicitly.
    """
    if environment is None:
        environment = config.ENV_LABEL

    sql = """
        INSERT INTO runs (model, dataset, search_strategy, seed, phase, environment, hyperparams, ablation)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING run_id
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (
                model,
                dataset,
                search_strategy,
                seed,
                phase,
                environment,
                json.dumps(hyperparams) if hyperparams else None,
                json.dumps(ablation)    if ablation    else None,
            ))
            run_id = str(cur.fetchone()[0])
    return run_id


def update_status(run_id: str, status: str, error_message: str = None):
    """
    Update run status. Optionally attach an error message on failure.
    status must be one of: pending | running | completed | failed
    """
    sql = """
        UPDATE runs
        SET status = %s, error_message = %s
        WHERE run_id = %s
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (status, error_message, run_id))


def store_metrics(run_id: str, metrics: dict):
    """
    Write metric values into the run row.
    Only keys that exist in METRIC_COLUMNS are written — everything else ignored.
    Callers can pass raw profiler or eval dicts without pre-filtering.
    """
    filtered = {k: v for k, v in metrics.items() if k in METRIC_COLUMNS}
    if not filtered:
        return

    assignments = ", ".join(f"{k} = %s" for k in filtered)
    values      = list(filtered.values()) + [run_id]
    sql         = f"UPDATE runs SET {assignments} WHERE run_id = %s"

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, values)


# query
def get_run(run_id: str) -> dict:
    """Fetch a single run by ID. Returns a dict or None."""
    sql = "SELECT * FROM runs WHERE run_id = %s"
    with get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, (run_id,))
            row = cur.fetchone()
    return dict(row) if row else None


def query_runs(
    model: str = None,
    dataset: str = None,
    search_strategy: str = None,
    phase: str = None,
    status: str = None,
    environment: str = None,
    ablation_only: bool = False,
) -> list[dict]:
    """
    Flexible query for analysis layer.
    All filters are optional — omit to return all runs.
    ablation_only=True returns only runs where ablation IS NOT NULL.
    """
    conditions = []
    values     = []

    if model:
        conditions.append("model = %s");            values.append(model)
    if dataset:
        conditions.append("dataset = %s");          values.append(dataset)
    if search_strategy:
        conditions.append("search_strategy = %s");  values.append(search_strategy)
    if phase:
        conditions.append("phase = %s");            values.append(phase)
    if status:
        conditions.append("status = %s");           values.append(status)
    if environment:
        conditions.append("environment = %s");      values.append(environment)
    if ablation_only:
        conditions.append("ablation IS NOT NULL")

    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    sql   = f"SELECT * FROM runs {where} ORDER BY created_at DESC"

    with get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, values)
            rows = cur.fetchall()
    return [dict(r) for r in rows]


# optuna integration
def get_optuna_storage() -> str:
    """
    Return the RDBStorage connection string for Optuna.
    Optuna manages its own tables in the same database.
    """
    return config.DATABASE_URL