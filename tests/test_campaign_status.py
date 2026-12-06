"""
tests/test_campaign_status.py
slurm/campaign_status.py: which cells count as done, and the check that blocks
Tier 1 / CPU batches until the main runs of their dataset/model are complete.
Uses the files backend in a temporary folder.
"""

import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).parent.parent / "slurm"))

import config
import db
import campaign_status as cs


@pytest.fixture
def files_backend(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DB_BACKEND", "files")
    monkeypatch.setattr(config, "RESULTS_DIR", str(tmp_path / "results"))
    return tmp_path


def _run(model="gcn", dataset="dblp", strategy="grid", seed=42, ablation=None,
         device=None, status="completed", inference=True):
    rid = db.create_training_run(model=model, dataset=dataset,
                                 search_strategy=strategy, seed=seed,
                                 ablation=ablation)
    db.update_training_status(rid, status)
    if device:
        db.store_training_metrics(rid, {"device": device})
    if status == "completed" and inference:
        iid = db.create_inference_run(rid)
        db.update_inference_status(iid, "completed")
    return rid


def test_parse_line():
    c = cs.parse_line("--model gcn --dataset dblp --strategy reuse --seed 42 "
                      "--ablation sparsify:0.5 --device cpu")
    assert c["ablation"] == {"type": "sparsify", "arg": "0.5"}
    assert c["seed"] == 42 and c["cpu"] is True


def test_cell_states(files_backend):
    _run(seed=42)                                   # done
    _run(seed=123, inference=False)                 # trained only
    _run(seed=456, status="failed")                 # failed
    st = cs.load_state()
    cell = lambda s: cs.parse_line(f"--model gcn --dataset dblp --strategy grid --seed {s}")
    assert cs.cell_state(cell(42), st) == "done"
    assert cs.cell_state(cell(123), st) == "trained"
    assert cs.cell_state(cell(456), st) == "failed"
    assert cs.cell_state(cs.parse_line(
        "--model gat --dataset dblp --strategy grid --seed 42"), st) == "todo"


def test_retry_after_failure_counts_as_done(files_backend):
    _run(seed=42, status="failed")
    _run(seed=42)
    st = cs.load_state()
    assert cs.cell_state(cs.parse_line(
        "--model gcn --dataset dblp --strategy grid --seed 42"), st) == "done"


def test_cpu_and_ablated_runs_are_separate_cells(files_backend):
    _run(strategy="reuse", device="cpu")
    st = cs.load_state()
    assert cs.cell_state(cs.parse_line(
        "--model gcn --dataset dblp --strategy reuse --seed 42 --device cpu"), st) == "done"
    assert cs.cell_state(cs.parse_line(
        "--model gcn --dataset dblp --strategy reuse --seed 42 "
        "--ablation sparsify:0.5"), st) == "todo"


def test_check_main_blocks_until_all_nine_done(files_backend, tmp_path, capsys):
    batch = tmp_path / "batch.txt"
    batch.write_text("--model gcn --dataset dblp --strategy reuse --seed 42 "
                     "--ablation sparsify:0.5\n")
    for st in config.SEARCH_STRATEGIES:
        for s in config.SEEDS[:-1]:
            _run(strategy=st, seed=s)
    assert cs.check_main(str(batch), cs.load_state()) == 1
    assert "dblp/gcn: 6/9" in capsys.readouterr().out

    for st in config.SEARCH_STRATEGIES:
        _run(strategy=st, seed=config.SEEDS[-1])
    assert cs.check_main(str(batch), cs.load_state()) == 0