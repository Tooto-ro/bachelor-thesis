"""
sync.py — load run records written by the files backend into Postgres.

The cluster writes one JSON file per record (DB_BACKEND=files):
    <results>/training/<run_id>.json
    <results>/inference/<inference_id>.json
This script upserts them into the local training / inference tables,
keeping the SAME ids. Running it again is safe: existing rows are updated,
nothing is duplicated.

Training rows are loaded first (inference rows reference them); inference
records whose training run is missing are skipped and reported.

Usage (on the laptop, DATABASE_URL pointing at local Postgres):
    python sync.py                     # reads config.RESULTS_DIR
    python sync.py from_vsc/results    # reads an rsync'd folder
"""

import json
import sys
from pathlib import Path

import config
import db


def _load_records(folder: Path) -> list[dict]:
    records = []
    for p in sorted(folder.glob("*.json")):
        with open(p, encoding="utf-8") as f:
            records.append(json.load(f))
    return records


def _upsert(cur, table: str, id_col: str, fields: list[str], record: dict):
    values = []
    for f in fields:
        v = record.get(f)
        if f in db.JSON_FIELDS and v is not None:
            v = json.dumps(v)
        values.append(v)
    cols         = ", ".join(fields)
    placeholders = ", ".join(["%s"] * len(fields))
    updates      = ", ".join(f"{f} = EXCLUDED.{f}"
                             for f in fields if f != id_col)
    cur.execute(
        f"INSERT INTO {table} ({cols}) VALUES ({placeholders}) "
        f"ON CONFLICT ({id_col}) DO UPDATE SET {updates}",
        values,
    )


def sync(results_dir: str = None) -> dict:
    """Upsert all records under results_dir. Returns counts."""
    root = Path(results_dir or config.RESULTS_DIR)
    training  = _load_records(root / "training")
    inference = _load_records(root / "inference")

    db._pg_create_schema()          # make sure tables exist (no-op if they do)

    counts = {"training": 0, "inference": 0, "inference_skipped": 0}
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            known = set()
            for rec in training:
                _upsert(cur, "training", "run_id", db.TRAINING_FIELDS, rec)
                known.add(rec["run_id"])
                counts["training"] += 1

            # inference rows need their training row (FK); check the DB too
            # in case the training run was synced in an earlier batch
            cur.execute("SELECT run_id::text FROM training")
            known |= {r[0] for r in cur.fetchall()}

            for rec in inference:
                if rec["training_run_id"] not in known:
                    counts["inference_skipped"] += 1
                    print(f"  skipped inference {rec['inference_id']}: "
                          f"training run {rec['training_run_id']} not found")
                    continue
                _upsert(cur, "inference", "inference_id",
                        db.INFERENCE_FIELDS, rec)
                counts["inference"] += 1
    return counts


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else None
    c = sync(folder)
    print(f"Synced {c['training']} training and {c['inference']} inference "
          f"records into Postgres"
          + (f" ({c['inference_skipped']} inference skipped)"
             if c["inference_skipped"] else ""))