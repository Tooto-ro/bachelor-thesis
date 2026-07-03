"""
tests/test_search.py
Integration tests for training/search.py.

Requires: PostgreSQL + MinIO running, DBLP cached locally.

To keep runtime sane, tests patch config with a tiny search space and a
small epoch budget (max_epochs rides inside the search space, which the
trainer reads from each trial's hyperparams).
"""

from pathlib import Path

import pytest

import config
import db
from training.search import run_search

# a tiny space: 2*2 = 4 grid combos, each capped at 5 epochs
TINY_SPACE = {
    "lr":         [0.01, 0.001],
    "hidden_dim": [8, 16],
    "max_epochs": [5],
    "patience":   [5],
    "min_epochs": [1],
}


@pytest.fixture(autouse=True)
def tiny_config(monkeypatch):
    """Shrink the search space and trial counts for fast tests."""
    monkeypatch.setattr(config, "GNN_SEARCH_SPACE", TINY_SPACE)
    monkeypatch.setattr(config, "RANDOM_SEARCH_TRIALS", 3)
    monkeypatch.setattr(config, "BAYESIAN_SEARCH_TRIALS", 3)
    yield


@pytest.fixture
def cleanup():
    """Delete training rows (cascades to inference) and checkpoints."""
    run_ids = []
    yield run_ids
    if run_ids:
        with db.get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM training WHERE run_id = ANY(%s::uuid[])",
                    (run_ids,),
                )
    for rid in run_ids:
        for p in Path(config.CHECKPOINT_DIR).glob(f"{rid}*.pt"):
            p.unlink()


def test_grid_search_completes(cleanup):
    run_id = run_search("gcn", "dblp", "grid", seed=42)
    cleanup.append(run_id)

    row = db.get_training_run(run_id)
    assert row["status"] == "completed"
    assert row["model"] == "gcn"
    assert row["search_strategy"] == "grid"
    assert row["seed"] == 42


def test_grid_winner_has_metrics_and_config(cleanup):
    run_id = run_search("gcn", "dblp", "grid", seed=42)
    cleanup.append(run_id)

    row = db.get_training_run(run_id)
    # winning hyperparams must come from the space
    assert row["hyperparams"]["lr"] in TINY_SPACE["lr"]
    assert row["hyperparams"]["hidden_dim"] in TINY_SPACE["hidden_dim"]
    # winner's own training metrics stored
    assert row["accuracy"] is not None
    assert row["energy_wh"] is not None
    assert row["num_params"] is not None


def test_grid_search_cost_aggregated(cleanup):
    run_id = run_search("gcn", "dblp", "grid", seed=42)
    cleanup.append(run_id)

    row = db.get_training_run(run_id)
    assert row["search_n_trials"] == 4          # 2 lr * 2 hidden_dim
    # total search cost must be at least the winner's own cost
    assert row["search_total_energy_wh"] >= row["energy_wh"]
    assert row["search_total_time_s"] >= row["wall_time_s"]


def test_winner_checkpoint_only(cleanup):
    run_id = run_search("gcn", "dblp", "grid", seed=42)
    cleanup.append(run_id)

    ckpt_dir = Path(config.CHECKPOINT_DIR)
    assert (ckpt_dir / f"{run_id}.pt").exists()
    # no trial leftovers
    assert list(ckpt_dir.glob(f"{run_id}_trial_*.pt")) == []


def test_random_search_respects_trial_count(cleanup):
    run_id = run_search("gcn", "dblp", "random", seed=42)
    cleanup.append(run_id)

    row = db.get_training_run(run_id)
    assert row["status"] == "completed"
    assert row["search_n_trials"] == 3          # patched RANDOM_SEARCH_TRIALS


def test_random_search_seeded_reproducible(cleanup):
    """Same seed => same winning config."""
    run_a = run_search("gcn", "dblp", "random", seed=123)
    cleanup.append(run_a)
    run_b = run_search("gcn", "dblp", "random", seed=123)
    cleanup.append(run_b)

    hp_a = db.get_training_run(run_a)["hyperparams"]
    hp_b = db.get_training_run(run_b)["hyperparams"]
    assert hp_a == hp_b


def test_bayesian_search_completes(cleanup):
    run_id = run_search("gcn", "dblp", "bayesian", seed=42)
    cleanup.append(run_id)

    row = db.get_training_run(run_id)
    assert row["status"] == "completed"
    assert row["search_n_trials"] == 3          # patched BAYESIAN_SEARCH_TRIALS
    assert row["hyperparams"]["lr"] in TINY_SPACE["lr"]


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        run_search("gcn", "dblp", "quantum", seed=42)


def test_unknown_model_marks_run_failed(cleanup):
    """A model missing from the registry fails every trial, so the search
    concludes with 'all trials failed' and the DB row is marked failed."""
    with pytest.raises(RuntimeError, match="trials failed"):
        run_search("graphsage", "dblp", "grid", seed=42)

    # the failed row exists with an error message
    rows = db.query_training_runs(model="graphsage", dataset="dblp",
                                  status="failed")
    assert len(rows) >= 1
    failed = rows[0]
    cleanup.append(str(failed["run_id"]))
    assert failed["error_message"] is not None