"""
tests/test_main.py
CLI behaviour of main.py that matters on the cluster: `run` must do inference
on exactly the training run its own search created, and `status` shows clean
runs only. Search, inference and the DB are faked, so no GPU/dataset/Postgres.
"""

import argparse

import pytest

import db
import main
import training.search
import evaluation.inference


def _args(**kw):
    base = dict(model="gcn", dataset="dblp", strategy="bayesian", seed=42,
                ablation=None, run_id=None, device="auto")
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture
def fake_pipeline(monkeypatch):
    """run_search returns 'own-run'; the DB also holds a NEWER completed run
    for the same cell (as a parallel job would create). Records which
    training run inference was called on."""
    called = {}
    rows = {
        "own-run":   {"run_id": "own-run",   "status": "completed",
                      "ablation": None},
        "other-run": {"run_id": "other-run", "status": "completed",
                      "ablation": {"type": "sparsify", "arg": "0.5"}},
    }
    summary = {"accuracy": 0.9, "macro_f1": 0.9, "hyperparams": {},
               "search_n_trials": 1, "search_total_energy_wh": 0.1,
               "search_total_time_s": 1.0}

    def fake_search(*a, **k):
        called["search_device"] = k.get("device")
        return "own-run"
    monkeypatch.setattr(training.search, "run_search", fake_search)
    monkeypatch.setattr(db, "get_training_run",
                        lambda rid: {**summary, **rows[rid]} if rid in rows else None)
    # newest-first, like the real query: the other job's run comes first
    monkeypatch.setattr(db, "query_training_runs",
                        lambda **k: [rows["other-run"], rows["own-run"]])

    def fake_inference(rid, device=None):
        called["training_run_id"] = rid
        called["inference_device"] = device
        return "inf-1"

    monkeypatch.setattr(evaluation.inference, "run_inference", fake_inference)
    monkeypatch.setattr(db, "get_inference_run", lambda iid: {
        "latency_p50_ms": 1.0, "latency_p95_ms": 1.0,
        "throughput_nodes_per_s": 1.0, "energy_wh": 0.01})
    return called


def test_run_does_inference_on_its_own_run(fake_pipeline):
    assert main.cmd_run(_args()) == 0
    assert fake_pipeline["training_run_id"] == "own-run"


def test_run_with_ablation_uses_its_own_run(fake_pipeline):
    assert main.cmd_run(_args(ablation="sparsify:0.5")) == 0
    assert fake_pipeline["training_run_id"] == "own-run"


def test_run_skips_inference_when_training_fails(monkeypatch, fake_pipeline):
    def boom(*a, **k):
        raise RuntimeError("all trials failed")
    monkeypatch.setattr(training.search, "run_search", boom)
    assert main.cmd_run(_args()) == 1
    assert "training_run_id" not in fake_pipeline


def test_status_counts_clean_runs_only(monkeypatch, capsys):
    clean   = {"run_id": "c", "status": "completed", "ablation": None}
    ablated = {"run_id": "a", "status": "completed",
               "ablation": {"type": "sparsify", "arg": "0.5"}}
    monkeypatch.setattr(db, "query_training_runs",
                        lambda **k: [ablated, clean]
                        if k.get("model") == "gcn" else [])
    monkeypatch.setattr(db, "query_inference_runs", lambda **k: [])

    assert main.cmd_status(argparse.Namespace(dataset="dblp")) == 0
    out = capsys.readouterr().out
    gcn_lines = [l for l in out.splitlines() if l.strip().startswith("gcn")]
    # one clean row per cell -> "OK", never "OK(2)"
    assert gcn_lines and all("(2)" not in l for l in gcn_lines)
    assert all("OK" in l for l in gcn_lines)

def test_run_passes_device_to_search_and_inference(fake_pipeline):
    assert main.cmd_run(_args(strategy="reuse", device="cpu")) == 0
    assert fake_pipeline["search_device"] == "cpu"
    assert fake_pipeline["inference_device"] == "cpu"


def test_inference_auto_uses_training_device(fake_pipeline):
    """--device auto must not force a device: run_inference then follows the
    device stored with the training run."""
    assert main.cmd_run(_args()) == 0
    assert fake_pipeline["search_device"] == "auto"
    assert fake_pipeline["inference_device"] is None


def test_parser_accepts_device():
    p = main.build_parser()
    a = p.parse_args(["run", "--model", "gcn", "--dataset", "dblp",
                      "--strategy", "reuse", "--seed", "42", "--device", "cpu"])
    assert a.device == "cpu"
    a = p.parse_args(["train", "--model", "gcn", "--dataset", "dblp",
                      "--strategy", "grid", "--seed", "42"])
    assert a.device == "auto"
    with pytest.raises(SystemExit):
        p.parse_args(["train", "--model", "gcn", "--dataset", "dblp",
                      "--strategy", "grid", "--seed", "42", "--device", "tpu"])