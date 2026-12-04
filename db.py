"""
db.py — storage interface for experiment runs.

All other modules interact with run storage through this file only.
Two interchangeable backends, selected by config.DB_BACKEND (.env):

    postgres — two tables (training, inference) in PostgreSQL. Used on the
               laptop for analysis.
    files    — one JSON file per record under config.RESULTS_DIR:
                   results/training/<run_id>.json
                   results/inference/<inference_id>.json
               Used on the cluster (no database server available). Each job
               writes only its own files, so parallel jobs never conflict.
               sync.py later loads these files into Postgres (same ids).

Both backends expose the same functions and return rows as plain dicts with
the same keys, so search/inference/main never know which one is active.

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
import os
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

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
    "epochs_run",            # epochs actually trained (KGE: phase 1 + 2)
    "train_val_gap",
    "val_accuracy",
    "val_macro_f1",
    # resource
    "wall_time_s",
    "time_per_epoch_s",
    "peak_vram_mb",          # peak tensor memory allocated by PyTorch
    "peak_vram_reserved_mb", # peak memory reserved by PyTorch's allocator
    "peak_ram_mb",           # peak process RSS (incl. dataset + runtime)
    "avg_gpu_pct",
    "avg_power_w",
    "energy_wh",
    "energy_method",         # "counter" | "sampled" | "unavailable" (profiler)
    "cpu_energy_wh",         # CPU package energy of the job's socket(s), RAPL
    "cpu_avg_power_w",
    "cpu_energy_method",     # "rapl" | "unavailable"
    "cpu_socket_exclusive",  # job owned all CPUs of the measured socket(s)
    "device",                # "cuda" | "cpu" — what the run trained on
    "num_params",
    # search cost (aggregate over all trials incl. the winner)
    "search_total_energy_wh",
    "search_total_cpu_energy_wh",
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
    "peak_vram_reserved_mb",
    "peak_ram_mb",
    "avg_gpu_pct",
    "avg_power_w",
    "energy_wh",             # whole measurement session
    "energy_per_pass_wh",    # energy_wh / energy_passes (comparable across models)
    "energy_passes",         # passes in the energy window (>= INFERENCE_RUNS)
    "energy_method",         # "counter" | "sampled" | "unavailable" (profiler)
    "cpu_energy_wh",
    "cpu_avg_power_w",
    "cpu_energy_method",
    "cpu_socket_exclusive",
    "device",                # "cuda" | "cpu"
    "wall_time_s",
}

# full column lists (shared by the files backend and sync.py)
TRAINING_FIELDS = (
    ["run_id", "model", "dataset", "search_strategy", "seed", "environment",
     "hyperparams", "ablation", "status", "error_message"]
    + sorted(TRAINING_METRIC_COLUMNS)
    + ["created_at", "updated_at"]
)
INFERENCE_FIELDS = (
    ["inference_id", "training_run_id", "environment", "status",
     "error_message"]
    + sorted(INFERENCE_METRIC_COLUMNS)
    + ["created_at", "updated_at"]
)
JSON_FIELDS = {"hyperparams", "ablation", "raw_latencies_ms"}


def _files() -> bool:
    return config.DB_BACKEND == "files"


# ══════════════════════════════════════════════════════════════════════════════
#  POSTGRES BACKEND
# ══════════════════════════════════════════════════════════════════════════════

def _real_dict_cursor():
    from psycopg2.extras import RealDictCursor
    return RealDictCursor


# ── connection ─────────────────────────────────────────────────────────────────
@contextmanager
def get_conn():
    """Yield a psycopg2 connection, commit on success, rollback on error.
    Postgres backend only (also used directly by sync.py and tests)."""
    import psycopg2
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
    epochs_run          INTEGER,
    train_val_gap       DOUBLE PRECISION,
    val_accuracy        DOUBLE PRECISION,
    val_macro_f1        DOUBLE PRECISION,

    -- resource metrics (the winning training run itself)
    wall_time_s         DOUBLE PRECISION,
    time_per_epoch_s    DOUBLE PRECISION,
    peak_vram_mb        DOUBLE PRECISION,
    avg_gpu_pct         DOUBLE PRECISION,
    avg_power_w         DOUBLE PRECISION,
    energy_wh           DOUBLE PRECISION,
    energy_method       TEXT,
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

    -- inference metrics: latency from INFERENCE_RUNS timed passes,
    -- energy from a session of >= INFERENCE_MIN_DURATION_S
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
    energy_per_pass_wh  DOUBLE PRECISION,
    energy_passes       INTEGER,
    energy_method       TEXT,
    wall_time_s         DOUBLE PRECISION,

    -- timestamps
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- migrations: columns added after the tables were first created
-- (no-ops on a fresh database; run automatically by create_schema / sync.py)
ALTER TABLE training  ADD COLUMN IF NOT EXISTS energy_method      TEXT;
ALTER TABLE training  ADD COLUMN IF NOT EXISTS epochs_run         INTEGER;
ALTER TABLE inference ADD COLUMN IF NOT EXISTS energy_per_pass_wh DOUBLE PRECISION;
ALTER TABLE inference ADD COLUMN IF NOT EXISTS energy_passes      INTEGER;
ALTER TABLE inference ADD COLUMN IF NOT EXISTS energy_method      TEXT;
ALTER TABLE training  ADD COLUMN IF NOT EXISTS peak_vram_reserved_mb DOUBLE PRECISION;
ALTER TABLE training  ADD COLUMN IF NOT EXISTS peak_ram_mb           DOUBLE PRECISION;
ALTER TABLE inference ADD COLUMN IF NOT EXISTS peak_vram_reserved_mb DOUBLE PRECISION;
ALTER TABLE inference ADD COLUMN IF NOT EXISTS peak_ram_mb           DOUBLE PRECISION;
ALTER TABLE training  ADD COLUMN IF NOT EXISTS cpu_energy_wh         DOUBLE PRECISION;
ALTER TABLE training  ADD COLUMN IF NOT EXISTS cpu_avg_power_w       DOUBLE PRECISION;
ALTER TABLE training  ADD COLUMN IF NOT EXISTS cpu_energy_method     TEXT;
ALTER TABLE training  ADD COLUMN IF NOT EXISTS cpu_socket_exclusive  BOOLEAN;
ALTER TABLE training  ADD COLUMN IF NOT EXISTS search_total_cpu_energy_wh DOUBLE PRECISION;
ALTER TABLE inference ADD COLUMN IF NOT EXISTS cpu_energy_wh         DOUBLE PRECISION;
ALTER TABLE inference ADD COLUMN IF NOT EXISTS cpu_avg_power_w       DOUBLE PRECISION;
ALTER TABLE inference ADD COLUMN IF NOT EXISTS cpu_energy_method     TEXT;
ALTER TABLE inference ADD COLUMN IF NOT EXISTS cpu_socket_exclusive  BOOLEAN;
ALTER TABLE training  ADD COLUMN IF NOT EXISTS device                TEXT;
ALTER TABLE inference ADD COLUMN IF NOT EXISTS device                TEXT;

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


def _pg_create_schema():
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
def _pg_create_training_run(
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


def _pg_update_training_status(run_id: str, status: str, error_message: str = None):
    _update_status("training", "run_id", run_id, status, error_message)


def _pg_store_training_metrics(run_id: str, metrics: dict):
    _store_metrics("training", "run_id", run_id, metrics, TRAINING_METRIC_COLUMNS)


def _pg_set_training_hyperparams(run_id: str, hyperparams: dict):
    """Set the winning hyperparams after a search concludes."""
    sql = "UPDATE training SET hyperparams = %s WHERE run_id = %s"
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (json.dumps(hyperparams), run_id))


def _pg_get_training_run(run_id: str) -> dict:
    sql = "SELECT * FROM training WHERE run_id = %s"
    with get_conn() as conn:
        with conn.cursor(cursor_factory=_real_dict_cursor()) as cur:
            cur.execute(sql, (run_id,))
            row = cur.fetchone()
    return dict(row) if row else None


def _pg_query_training_runs(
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
        with conn.cursor(cursor_factory=_real_dict_cursor()) as cur:
            cur.execute(sql, values)
            rows = cur.fetchall()
    return [dict(r) for r in rows]


# ── inference table ────────────────────────────────────────────────────────────
def _pg_create_inference_run(training_run_id: str, environment: str = None) -> str:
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


def _pg_update_inference_status(inference_id: str, status: str, error_message: str = None):
    _update_status("inference", "inference_id", inference_id, status, error_message)


def _pg_store_inference_metrics(inference_id: str, metrics: dict):
    _store_metrics("inference", "inference_id", inference_id,
                   metrics, INFERENCE_METRIC_COLUMNS)


def _pg_get_inference_run(inference_id: str) -> dict:
    sql = "SELECT * FROM inference WHERE inference_id = %s"
    with get_conn() as conn:
        with conn.cursor(cursor_factory=_real_dict_cursor()) as cur:
            cur.execute(sql, (inference_id,))
            row = cur.fetchone()
    return dict(row) if row else None


def _pg_query_inference_runs(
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
        with conn.cursor(cursor_factory=_real_dict_cursor()) as cur:
            cur.execute(sql, values)
            rows = cur.fetchall()
    return [dict(r) for r in rows]



# ══════════════════════════════════════════════════════════════════════════════
#  FILES BACKEND
# ══════════════════════════════════════════════════════════════════════════════

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_default(o):
    """Encode numpy scalars / other odd types that json can't handle."""
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def _dir(kind: str) -> Path:
    d = Path(config.RESULTS_DIR) / kind
    d.mkdir(parents=True, exist_ok=True)
    return d


def _path(kind: str, rid: str) -> Path:
    return _dir(kind) / f"{rid}.json"


def _read(kind: str, rid: str) -> dict | None:
    p = _path(kind, str(rid))
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _write(kind: str, rid: str, record: dict):
    """Atomic write: temp file in the same dir, then rename over the target."""
    p   = _path(kind, rid)
    tmp = p.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, default=_json_default)
    os.replace(tmp, p)


def _as_row(record: dict) -> dict:
    """Return a copy shaped like a Postgres row (timestamps as datetimes)."""
    row = dict(record)
    for k in ("created_at", "updated_at"):
        if isinstance(row.get(k), str):
            row[k] = datetime.fromisoformat(row[k])
    return row


def _fs_update(kind: str, rid: str, changes: dict):
    record = _read(kind, rid)
    if record is None:
        raise ValueError(f"No {kind} record {rid}")
    record.update(changes)
    record["updated_at"] = _now_iso()
    _write(kind, rid, record)


def _fs_query(kind: str, filters: dict) -> list[dict]:
    rows = []
    for p in _dir(kind).glob("*.json"):
        with open(p, encoding="utf-8") as f:
            rec = json.load(f)
        if all(rec.get(k) == v for k, v in filters.items()):
            rows.append(rec)
    rows.sort(key=lambda r: r["created_at"], reverse=True)
    return [_as_row(r) for r in rows]


def _fs_create_training_run(model, dataset, search_strategy, seed,
                            hyperparams=None, ablation=None,
                            environment=None) -> str:
    run_id = str(uuid.uuid4())
    now    = _now_iso()
    record = {f: None for f in TRAINING_FIELDS}
    record.update(
        run_id=run_id, model=model, dataset=dataset,
        search_strategy=search_strategy, seed=seed,
        environment=environment or config.ENV_LABEL,
        hyperparams=hyperparams or None, ablation=ablation or None,
        status="pending", created_at=now, updated_at=now,
    )
    _write("training", run_id, record)
    return run_id


def _fs_query_training_runs(model=None, dataset=None, search_strategy=None,
                            seed=None, status=None, environment=None,
                            ablation_only=False) -> list[dict]:
    filters = {}
    if model:           filters["model"] = model
    if dataset:         filters["dataset"] = dataset
    if search_strategy: filters["search_strategy"] = search_strategy
    if seed is not None: filters["seed"] = seed
    if status:          filters["status"] = status
    if environment:     filters["environment"] = environment
    rows = _fs_query("training", filters)
    if ablation_only:
        rows = [r for r in rows if r["ablation"] is not None]
    return rows


def _fs_create_inference_run(training_run_id, environment=None) -> str:
    if _read("training", training_run_id) is None:
        # mirrors the Postgres foreign-key constraint
        raise ValueError(f"No training run {training_run_id} "
                         f"(inference must reference an existing run)")
    inference_id = str(uuid.uuid4())
    now    = _now_iso()
    record = {f: None for f in INFERENCE_FIELDS}
    record.update(
        inference_id=inference_id, training_run_id=str(training_run_id),
        environment=environment or config.ENV_LABEL,
        status="pending", created_at=now, updated_at=now,
    )
    _write("inference", inference_id, record)
    return inference_id


def _fs_query_inference_runs(training_run_id=None, status=None,
                             environment=None) -> list[dict]:
    filters = {}
    if training_run_id: filters["training_run_id"] = str(training_run_id)
    if status:          filters["status"] = status
    if environment:     filters["environment"] = environment
    return _fs_query("inference", filters)


# ══════════════════════════════════════════════════════════════════════════════
#  PUBLIC API — dispatches to the active backend
# ══════════════════════════════════════════════════════════════════════════════

def create_schema():
    """Postgres: create tables. Files: create the result folders."""
    if _files():
        _dir("training"); _dir("inference")
        print(f"Results folder ready: {config.RESULTS_DIR}")
    else:
        _pg_create_schema()


# ── training ───────────────────────────────────────────────────────────────────
def create_training_run(model: str, dataset: str, search_strategy: str,
                        seed: int, hyperparams: dict = None,
                        ablation: dict = None, environment: str = None) -> str:
    """New training record with status='pending'. Returns run_id.
    environment defaults to config.ENV_LABEL."""
    if _files():
        return _fs_create_training_run(model, dataset, search_strategy, seed,
                                       hyperparams, ablation, environment)
    return _pg_create_training_run(model, dataset, search_strategy, seed,
                                   hyperparams, ablation, environment)


def update_training_status(run_id: str, status: str, error_message: str = None):
    if _files():
        return _fs_update("training", run_id,
                          {"status": status, "error_message": error_message})
    return _pg_update_training_status(run_id, status, error_message)


def store_training_metrics(run_id: str, metrics: dict):
    if _files():
        filtered = {k: v for k, v in metrics.items()
                    if k in TRAINING_METRIC_COLUMNS}
        if filtered:
            _fs_update("training", run_id, filtered)
        return
    return _pg_store_training_metrics(run_id, metrics)


def set_training_hyperparams(run_id: str, hyperparams: dict):
    """Set the winning hyperparams after a search concludes."""
    if _files():
        return _fs_update("training", run_id, {"hyperparams": hyperparams})
    return _pg_set_training_hyperparams(run_id, hyperparams)


def get_training_run(run_id: str) -> dict:
    if _files():
        rec = _read("training", run_id)
        return _as_row(rec) if rec else None
    return _pg_get_training_run(run_id)


def query_training_runs(model: str = None, dataset: str = None,
                        search_strategy: str = None, seed: int = None,
                        status: str = None, environment: str = None,
                        ablation_only: bool = False) -> list[dict]:
    """Flexible query, newest first. All filters optional."""
    fn = _fs_query_training_runs if _files() else _pg_query_training_runs
    return fn(model=model, dataset=dataset, search_strategy=search_strategy,
              seed=seed, status=status, environment=environment,
              ablation_only=ablation_only)


# ── inference ──────────────────────────────────────────────────────────────────
def create_inference_run(training_run_id: str, environment: str = None) -> str:
    """New inference record linked to a training run. Returns inference_id."""
    if _files():
        return _fs_create_inference_run(training_run_id, environment)
    return _pg_create_inference_run(training_run_id, environment)


def update_inference_status(inference_id: str, status: str,
                            error_message: str = None):
    if _files():
        return _fs_update("inference", inference_id,
                          {"status": status, "error_message": error_message})
    return _pg_update_inference_status(inference_id, status, error_message)


def store_inference_metrics(inference_id: str, metrics: dict):
    if _files():
        filtered = {k: v for k, v in metrics.items()
                    if k in INFERENCE_METRIC_COLUMNS}
        if filtered:
            _fs_update("inference", inference_id, filtered)
        return
    return _pg_store_inference_metrics(inference_id, metrics)


def get_inference_run(inference_id: str) -> dict:
    if _files():
        rec = _read("inference", inference_id)
        return _as_row(rec) if rec else None
    return _pg_get_inference_run(inference_id)


def query_inference_runs(training_run_id: str = None, status: str = None,
                         environment: str = None) -> list[dict]:
    fn = _fs_query_inference_runs if _files() else _pg_query_inference_runs
    return fn(training_run_id=training_run_id, status=status,
              environment=environment)