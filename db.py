"""
db.py — PostgreSQL interface for experiment runs.

All other modules interact with the database through this file only.
Nothing else should import psycopg2 or sqlalchemy directly.

Two tables:
    training  — one row per trained model. For searched runs this is the
                WINNING model of a hyperparameter search; the search's total
                cost is recorded in the search_* columns. Ablation runs are
                normal training rows with the ablation column populated.
    inference — one row per inference measurement session (the aggregate of
                INFERENCE_RUNS forward passes) on a trained model. Linked to
                its training row via training_run_id.

Usage:
    run_id = create_training_run(model="gcn", dataset="dblp", ...)
    update_training_status(run_id, "running")
    store_training_metrics(run_id, {...})
    update_training_status(run_id, "completed")

    inf_id = create_inference_run(training_run_id=run_id)
    store_inference_metrics(inf_id, {...})
    update_inference_status(inf_id, "completed")
"""

import json
import psycopg2
from psycopg2.extras import RealDictCursor
from contextlib import contextmanager

import config

# ── metric allowlists ──────────────────────────────────────────────────────────
# store_*_metrics() only writes keys in these sets — anything else is ignored,
# so callers can pass raw profiler/eval dicts without pre-filtering.

TRAINING_METRIC_COLUMNS = {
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
    "num_params",
    # search cost (aggregate over all trials incl. the winner)
    "search_total_energy_wh",
    "search_total_time_s",
    "search_n_trials",
}

INFERENCE_METRIC_COLUMNS = {
    "throughput_nodes_per_s",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_mean_ms",
    "raw_latencies_ms",      # JSONB — list of the individual pass latencies
    "peak_vram_mb",
    "avg_gpu_pct",
    "avg_power_w",
    "energy_wh",
    "wall_time_s",
}

# ── connection ─────────────────────────────────────────────────────────────────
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

# ── schema ─────────────────────────────────────────────────────────────────────
CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS training (
    -- identity
    run_id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    model           TEXT NOT NULL,
    dataset         TEXT NOT NULL,
    search_strategy TEXT NOT NULL,
    seed            INTEGER NOT NULL,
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

    -- resource metrics (the winning training run itself)
    wall_time_s         DOUBLE PRECISION,
    time_per_epoch_s    DOUBLE PRECISION,
    peak_vram_mb        DOUBLE PRECISION,
    avg_gpu_pct         DOUBLE PRECISION,
    avg_power_w         DOUBLE PRECISION,
    energy_wh           DOUBLE PRECISION,
    num_params          BIGINT,

    -- search cost (aggregate across ALL trials of the search, incl. winner)
    search_total_energy_wh  DOUBLE PRECISION,
    search_total_time_s     DOUBLE PRECISION,
    search_n_trials         INTEGER,

    -- timestamps
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS inference (
    -- identity
    inference_id    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    training_run_id UUID NOT NULL REFERENCES training(run_id) ON DELETE CASCADE,
    environment     TEXT NOT NULL,

    -- status
    status          TEXT NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending', 'running', 'completed', 'failed')),
    error_message   TEXT,

    -- inference metrics (aggregate over INFERENCE_RUNS passes)
    throughput_nodes_per_s  DOUBLE PRECISION,
    latency_p50_ms          DOUBLE PRECISION,
    latency_p95_ms          DOUBLE PRECISION,
    latency_mean_ms         DOUBLE PRECISION,
    raw_latencies_ms        JSONB,

    -- resource metrics
    peak_vram_mb        DOUBLE PRECISION,
    avg_gpu_pct         DOUBLE PRECISION,
    avg_power_w         DOUBLE PRECISION,
    energy_wh           DOUBLE PRECISION,
    wall_time_s         DOUBLE PRECISION,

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

DROP TRIGGER IF EXISTS training_updated_at ON training;
CREATE TRIGGER training_updated_at
    BEFORE UPDATE ON training
    FOR EACH ROW EXECUTE FUNCTION update_updated_at();

DROP TRIGGER IF EXISTS inference_updated_at ON inference;
CREATE TRIGGER inference_updated_at
    BEFORE UPDATE ON inference
    FOR EACH ROW EXECUTE FUNCTION update_updated_at();
"""


def create_schema():
    """Create both tables and triggers if they don't exist."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(CREATE_TABLES_SQL)
    print("Schema ready.")


# ── shared helpers ─────────────────────────────────────────────────────────────
def _store_metrics(table: str, id_column: str, row_id: str,
                   metrics: dict, allowlist: set):
    """Write allowlisted metric values into a row. JSON-encodes list/dict values."""
    filtered = {k: v for k, v in metrics.items() if k in allowlist}
    if not filtered:
        return

    # JSONB columns arrive as python lists/dicts — encode them
    encoded = {
        k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
        for k, v in filtered.items()
    }

    assignments = ", ".join(f"{k} = %s" for k in encoded)
    values      = list(encoded.values()) + [row_id]
    sql         = f"UPDATE {table} SET {assignments} WHERE {id_column} = %s"

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, values)


def _update_status(table: str, id_column: str, row_id: str,
                   status: str, error_message: str = None):
    sql = f"""
        UPDATE {table}
        SET status = %s, error_message = %s
        WHERE {id_column} = %s
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (status, error_message, row_id))


# ── training table ─────────────────────────────────────────────────────────────
def create_training_run(
    model: str,
    dataset: str,
    search_strategy: str,
    seed: int,
    hyperparams: dict = None,
    ablation: dict = None,
    environment: str = None,
) -> str:
    """
    Insert a new training row with status='pending'. Returns run_id.
    environment defaults to config.ENV_LABEL.
    """
    if environment is None:
        environment = config.ENV_LABEL

    sql = """
        INSERT INTO training (model, dataset, search_strategy, seed, environment, hyperparams, ablation)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        RETURNING run_id
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (
                model,
                dataset,
                search_strategy,
                seed,
                environment,
                json.dumps(hyperparams) if hyperparams else None,
                json.dumps(ablation)    if ablation    else None,
            ))
            run_id = str(cur.fetchone()[0])
    return run_id


def update_training_status(run_id: str, status: str, error_message: str = None):
    _update_status("training", "run_id", run_id, status, error_message)


def store_training_metrics(run_id: str, metrics: dict):
    _store_metrics("training", "run_id", run_id, metrics, TRAINING_METRIC_COLUMNS)


def set_training_hyperparams(run_id: str, hyperparams: dict):
    """Set the winning hyperparams after a search concludes."""
    sql = "UPDATE training SET hyperparams = %s WHERE run_id = %s"
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (json.dumps(hyperparams), run_id))


def get_training_run(run_id: str) -> dict:
    sql = "SELECT * FROM training WHERE run_id = %s"
    with get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, (run_id,))
            row = cur.fetchone()
    return dict(row) if row else None


def query_training_runs(
    model: str = None,
    dataset: str = None,
    search_strategy: str = None,
    seed: int = None,
    status: str = None,
    environment: str = None,
    ablation_only: bool = False,
) -> list[dict]:
    """Flexible query. All filters optional."""
    conditions = []
    values     = []

    if model:
        conditions.append("model = %s");            values.append(model)
    if dataset:
        conditions.append("dataset = %s");          values.append(dataset)
    if search_strategy:
        conditions.append("search_strategy = %s");  values.append(search_strategy)
    if seed is not None:
        conditions.append("seed = %s");             values.append(seed)
    if status:
        conditions.append("status = %s");           values.append(status)
    if environment:
        conditions.append("environment = %s");      values.append(environment)
    if ablation_only:
        conditions.append("ablation IS NOT NULL")

    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    sql   = f"SELECT * FROM training {where} ORDER BY created_at DESC"

    with get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, values)
            rows = cur.fetchall()
    return [dict(r) for r in rows]


# ── inference table ────────────────────────────────────────────────────────────
def create_inference_run(training_run_id: str, environment: str = None) -> str:
    """
    Insert a new inference row linked to a training run. Returns inference_id.
    environment defaults to config.ENV_LABEL (may differ from the training env).
    """
    if environment is None:
        environment = config.ENV_LABEL

    sql = """
        INSERT INTO inference (training_run_id, environment)
        VALUES (%s, %s)
        RETURNING inference_id
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (training_run_id, environment))
            inference_id = str(cur.fetchone()[0])
    return inference_id


def update_inference_status(inference_id: str, status: str, error_message: str = None):
    _update_status("inference", "inference_id", inference_id, status, error_message)


def store_inference_metrics(inference_id: str, metrics: dict):
    _store_metrics("inference", "inference_id", inference_id,
                   metrics, INFERENCE_METRIC_COLUMNS)


def get_inference_run(inference_id: str) -> dict:
    sql = "SELECT * FROM inference WHERE inference_id = %s"
    with get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, (inference_id,))
            row = cur.fetchone()
    return dict(row) if row else None


def query_inference_runs(
    training_run_id: str = None,
    status: str = None,
    environment: str = None,
) -> list[dict]:
    """Query inference rows, optionally filtered by their training run."""
    conditions = []
    values     = []

    if training_run_id:
        conditions.append("training_run_id = %s"); values.append(training_run_id)
    if status:
        conditions.append("status = %s");          values.append(status)
    if environment:
        conditions.append("environment = %s");     values.append(environment)

    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    sql   = f"SELECT * FROM inference {where} ORDER BY created_at DESC"

    with get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, values)
            rows = cur.fetchall()
    return [dict(r) for r in rows]


# ── optuna integration ─────────────────────────────────────────────────────────
def get_optuna_storage() -> str:
    """
    Return the RDBStorage connection string for Optuna (Bayesian search).
    Optuna manages its own separate tables in the same database.
    """
    return config.DATABASE_URL