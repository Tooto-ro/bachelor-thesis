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
import training.search as search
from training.search import run_search, _random_configs, _grid_configs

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
    """Shrink the search space and trial counts for fast tests.
    Defaults to the Postgres backend; the files-backend tests override."""
    monkeypatch.setattr(config, "DB_BACKEND", "postgres")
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


@pytest.mark.postgres
def test_grid_search_completes(cleanup):
    run_id = run_search("gcn", "dblp", "grid", seed=42)
    cleanup.append(run_id)

    row = db.get_training_run(run_id)
    assert row["status"] == "completed"
    assert row["model"] == "gcn"
    assert row["search_strategy"] == "grid"
    assert row["seed"] == 42


@pytest.mark.postgres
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


@pytest.mark.postgres
def test_grid_search_cost_aggregated(cleanup):
    run_id = run_search("gcn", "dblp", "grid", seed=42)
    cleanup.append(run_id)

    row = db.get_training_run(run_id)
    assert row["search_n_trials"] == 4          # 2 lr * 2 hidden_dim
    # total search cost must be at least the winner's own cost
    assert row["search_total_energy_wh"] >= row["energy_wh"]
    assert row["search_total_time_s"] >= row["wall_time_s"]


@pytest.mark.postgres
def test_winner_checkpoint_only(cleanup):
    run_id = run_search("gcn", "dblp", "grid", seed=42)
    cleanup.append(run_id)

    ckpt_dir = Path(config.CHECKPOINT_DIR)
    assert (ckpt_dir / f"{run_id}.pt").exists()
    # no trial leftovers
    assert list(ckpt_dir.glob(f"{run_id}_trial_*.pt")) == []


@pytest.mark.postgres
def test_random_search_respects_trial_count(cleanup):
    run_id = run_search("gcn", "dblp", "random", seed=42)
    cleanup.append(run_id)

    row = db.get_training_run(run_id)
    assert row["status"] == "completed"
    assert row["search_n_trials"] == 3          # patched RANDOM_SEARCH_TRIALS


@pytest.mark.postgres
def test_random_search_seeded_reproducible(cleanup):
    """Same seed => same winning config."""
    run_a = run_search("gcn", "dblp", "random", seed=123)
    cleanup.append(run_a)
    run_b = run_search("gcn", "dblp", "random", seed=123)
    cleanup.append(run_b)

    hp_a = db.get_training_run(run_a)["hyperparams"]
    hp_b = db.get_training_run(run_b)["hyperparams"]
    assert hp_a == hp_b


@pytest.mark.postgres
def test_bayesian_search_completes(cleanup):
    run_id = run_search("gcn", "dblp", "bayesian", seed=42)
    cleanup.append(run_id)

    row = db.get_training_run(run_id)
    assert row["status"] == "completed"
    # repeated suggestions are not retrained, so <= the trial budget
    assert 1 <= row["search_n_trials"] <= 3     # patched BAYESIAN_SEARCH_TRIALS
    assert row["hyperparams"]["lr"] in TINY_SPACE["lr"]


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        run_search("gcn", "dblp", "quantum", seed=42)


@pytest.mark.postgres
def test_unknown_model_marks_run_failed(cleanup):
    """A model with no family raises at search level; row marked failed."""
    with pytest.raises(ValueError, match="Unknown model family"):
        run_search("notamodel", "dblp", "grid", seed=42)

    rows = db.query_training_runs(model="notamodel", dataset="dblp",
                                  status="failed")
    assert len(rows) >= 1
    failed = rows[0]
    cleanup.append(str(failed["run_id"]))
    assert failed["error_message"] is not None


@pytest.mark.postgres
def test_reuse_borrows_best_clean_config(cleanup):
    """reuse must copy the best-val clean winner's hyperparams, run one
    training, and store the ablation spec."""
    clean = run_search("gcn", "dblp", "grid", seed=42)
    cleanup.append(clean)

    reused = run_search("gcn", "dblp", "reuse", seed=42,
                        ablation="sparsify:0.5")
    cleanup.append(reused)

    reused_row = db.get_training_run(reused)
    assert reused_row["status"] == "completed"
    # reuse borrows from the BEST clean run in the DB (which may be an
    # older real run, not necessarily the one created above)
    clean_rows = [r for r in db.query_training_runs(
                      model="gcn", dataset="dblp", status="completed")
                  if r["ablation"] is None
                  and r["search_strategy"] in config.SEARCH_STRATEGIES
                  and r.get("device") != "cpu"
                  and r.get("val_macro_f1") is not None]
    best = max(clean_rows, key=lambda r: r["val_macro_f1"])
    assert reused_row["hyperparams"] == best["hyperparams"]
    assert reused_row["search_n_trials"] == 1
    assert reused_row["ablation"] == {"type": "sparsify", "arg": "0.5"}



# ── files backend (the cluster path) ───────────────────────────────────────────

@pytest.fixture
def files_backend(monkeypatch, tmp_path):
    """Run searches exactly as on the cluster: results, logs and checkpoints
    as files under a temporary DATA_ROOT, no Postgres/MinIO involved."""
    monkeypatch.setattr(config, "DB_BACKEND", "files")
    monkeypatch.setattr(config, "LOG_BACKEND", "local")
    monkeypatch.setattr(config, "RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setattr(config, "LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(config, "CHECKPOINT_DIR", str(tmp_path / "checkpoints"))
    return tmp_path


def test_files_backend_grid_writes_result_file(files_backend):
    run_id = run_search("gcn", "dblp", "grid", seed=42)

    result = files_backend / "results" / "training" / f"{run_id}.json"
    assert result.exists()
    row = db.get_training_run(run_id)
    assert row["status"] == "completed"
    assert row["search_n_trials"] == 4
    assert (files_backend / "checkpoints" / f"{run_id}.pt").exists()
    # log events written as files in the per-run folder
    log_dir = files_backend / "logs" / "gcn" / "dblp" / run_id
    assert any(p.name.endswith("search_completed.json")
               for p in log_dir.glob("*.json"))


def test_files_backend_bayesian_in_memory(files_backend):
    """Bayesian search must work with no database at all (in-memory Optuna)."""
    run_id = run_search("gcn", "dblp", "bayesian", seed=42)
    assert db.get_training_run(run_id)["status"] == "completed"


def test_files_backend_reuse_reads_result_files(files_backend):
    """reuse must find the clean winner through the files backend."""
    clean  = run_search("gcn", "dblp", "grid", seed=42)
    reused = run_search("gcn", "dblp", "reuse", seed=42,
                        ablation="sparsify:0.5")
    assert (db.get_training_run(reused)["hyperparams"]
            == db.get_training_run(clean)["hyperparams"])


def test_reuse_without_clean_run_fails(files_backend):
    """reuse with no clean run for the cell must fail the row. Runs on an
    empty results folder so no earlier clean run can exist."""
    with pytest.raises(ValueError, match="reuse needs"):
        run_search("graphsage", "acm", "reuse", seed=42)
    rows = db.query_training_runs(model="graphsage", dataset="acm",
                                  search_strategy="reuse", status="failed")
    assert len(rows) == 1
    assert rows[0]["error_message"] is not None


# ── distinct configs (no repeated trainings) ───────────────────────────────────

SPACE_48 = {"lr": [1e-3, 1e-4], "hidden_dim": [64, 128, 256],
            "num_layers": [2, 3], "dropout": [0.3, 0.5],
            "weight_decay": [0.0, 1e-5]}


def test_random_configs_are_distinct():
    cfgs = _random_configs(SPACE_48, 30, seed=42)
    assert len(cfgs) == 30
    assert len({tuple(sorted(c.items())) for c in cfgs}) == 30
    grid = _grid_configs(SPACE_48)
    assert all(c in grid for c in cfgs)


def test_random_configs_reproducible_per_seed():
    assert _random_configs(SPACE_48, 30, 42) == _random_configs(SPACE_48, 30, 42)
    assert _random_configs(SPACE_48, 30, 42) != _random_configs(SPACE_48, 30, 123)


def test_random_configs_capped_at_grid_size():
    cfgs = _random_configs(TINY_SPACE, 10, seed=42)     # grid has 4 configs
    assert len(cfgs) == 4


@pytest.fixture
def fake_training(monkeypatch, files_backend):
    """Replace data loading, model building and training with fast fakes and
    record every config that would actually be trained."""
    trained = []

    def fake_train(model, data, hyperparams, run_id, logger=None, device=None):
        trained.append(dict(hyperparams))
        # deterministic score per config so the winner is well-defined
        score = hyperparams["lr"] * 10 + hyperparams["hidden_dim"] / 1000
        return {"val_macro_f1": score, "val_accuracy": score,
                "energy_wh": 0.01, "wall_time_s": 0.1, "accuracy": score,
                "history": []}

    monkeypatch.setattr(search, "_prepare_data", lambda *a, **k: {})
    monkeypatch.setattr(search, "_build_model", lambda *a, **k: None)
    monkeypatch.setattr(search, "train_model", fake_train)
    return trained


def test_random_search_trains_each_config_once(fake_training, monkeypatch):
    monkeypatch.setattr(config, "GNN_SEARCH_SPACE", SPACE_48)
    monkeypatch.setattr(config, "RANDOM_SEARCH_TRIALS", 30)
    run_id = run_search("gcn", "dblp", "random", seed=42)

    keys = [tuple(sorted(c.items())) for c in fake_training]
    assert len(keys) == 30 == len(set(keys))
    assert db.get_training_run(run_id)["search_n_trials"] == 30


def test_bayesian_repeats_are_not_retrained(fake_training, monkeypatch):
    """TINY_SPACE has only 4 configs, so 12 suggestions must repeat;
    each config may be trained at most once."""
    monkeypatch.setattr(config, "BAYESIAN_SEARCH_TRIALS", 12)
    run_id = run_search("gcn", "dblp", "bayesian", seed=42)

    keys = [tuple(sorted(c.items())) for c in fake_training]
    assert len(keys) == len(set(keys)) <= 4
    row = db.get_training_run(run_id)
    assert row["search_n_trials"] == len(keys)
    assert row["status"] == "completed"

# ── reuse only borrows from GPU search winners ─────────────────────────────────

def test_best_clean_config_ignores_cpu_and_reuse_rows(monkeypatch):
    """A CPU retrain (clean, strategy reuse) with a higher val score must never
    become the config that Tier 1 / the CPU runs borrow."""
    rows = [
        {"ablation": None, "search_strategy": "grid", "device": "cuda",
         "hyperparams": {"lr": 1e-3}, "val_macro_f1": 0.80},
        {"ablation": None, "search_strategy": "reuse", "device": "cpu",
         "hyperparams": {"lr": 9.9}, "val_macro_f1": 0.99},
        {"ablation": None, "search_strategy": "reuse", "device": "cuda",
         "hyperparams": {"lr": 8.8}, "val_macro_f1": 0.98},
        {"ablation": None, "search_strategy": "bayesian",      # pre-device row
         "hyperparams": {"lr": 1e-4}, "val_macro_f1": 0.85},
    ]
    monkeypatch.setattr(db, "query_training_runs", lambda **k: rows)
    assert search._best_clean_config("gcn", "dblp") == {"lr": 1e-4}