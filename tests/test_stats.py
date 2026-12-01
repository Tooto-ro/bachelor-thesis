"""
tests/test_stats.py
analysis/stats.py on fake rows (no database): sample std, environment
filter, per-pass inference energy, ablation baselines, Tier-2 table.
"""

import numpy as np
import pytest

import config
import db
from analysis import stats

SPARSE = {"type": "sparsify", "arg": "0.5"}
HP_A, HP_B = {"lr": 1e-3}, {"lr": 1e-4}


def _t(run_id, model="gcn", strategy="bayesian", seed=42, f1=0.8,
       env="vsc5", ablation=None, hp=HP_A, energy=1.0, search_energy=10.0):
    return {"run_id": run_id, "model": model, "dataset": "dblp",
            "search_strategy": strategy, "seed": seed, "environment": env,
            "status": "completed", "ablation": ablation, "hyperparams": hp,
            "accuracy": f1, "macro_f1": f1, "energy_wh": energy,
            "wall_time_s": 1.0, "peak_vram_mb": 100.0, "convergence_epoch": 5,
            "num_params": 10, "search_total_energy_wh": search_energy,
            "search_total_time_s": 1.0, "search_n_trials": 3}


@pytest.fixture
def fake_db(monkeypatch):
    runs = [
        _t("c1", seed=42,  f1=0.80), _t("c2", seed=123, f1=0.82),
        _t("c3", seed=456, f1=0.84),
        _t("laptop", seed=42, f1=0.10, env="local"),          # must be ignored
        _t("f1", strategy="reuse", seed=42,  f1=0.70, ablation=SPARSE),
        _t("f2", strategy="reuse", seed=123, f1=0.72, ablation=SPARSE),
        _t("r1", seed=42,  f1=0.76, ablation=SPARSE, hp=HP_B),
        _t("r2", seed=123, f1=0.78, ablation=SPARSE, hp=HP_B),
    ]
    infs = [{"inference_id": "i1", "training_run_id": "c1",
             "status": "completed", "latency_p50_ms": 1.0,
             "latency_p95_ms": 2.0, "throughput_nodes_per_s": 100.0,
             "energy_wh": 5.0, "energy_per_pass_wh": 0.001,
             "peak_vram_mb": 50.0}]
    by_id = {r["run_id"]: r for r in runs}
    monkeypatch.setattr(db, "query_training_runs", lambda **k: list(runs))
    monkeypatch.setattr(db, "query_inference_runs", lambda **k: list(infs))
    monkeypatch.setattr(db, "get_training_run", lambda rid: by_id.get(rid))
    monkeypatch.setattr(stats, "ENVIRONMENT", "vsc5")
    monkeypatch.setattr(stats, "_lines", [])
    return stats._lines


def test_ms_uses_sample_std():
    vals = [0.80, 0.82, 0.84]
    expected = f"{np.mean(vals):.4f} ±{np.std(vals, ddof=1):.4f}"
    assert stats.ms(vals) == expected
    assert stats.ms([0.5]) == "0.5000"
    assert stats.ms([None]) == "-"


def test_environment_filter(fake_db):
    ids = {r["run_id"] for r in stats._training_runs()}
    assert "laptop" not in ids and "c1" in ids


def test_clean_results_exclude_other_env_and_ablations(fake_db):
    stats.clean_results()
    text = "\n".join(fake_db)
    assert "(n=3)" in text                         # c1-c3 only


def test_inference_reports_per_pass_energy(fake_db):
    stats.inference_stats()
    text = "\n".join(fake_db)
    assert "energy/pass_wh: 0.0010" in text
    # training 1.0 Wh / 0.001 Wh per pass = 1000 passes; search 10 Wh = 10000
    assert "passes = training energy: 1000.0000" in text
    assert "passes = search energy  : 10000.0000" in text


def test_tier1_baseline_is_borrowed_config():
    clean = [_t("a", hp=HP_A), _t("b", hp=HP_B)]
    specs = [_t("f", strategy="reuse", ablation=SPARSE, hp=HP_A)]
    base = stats._baseline(clean, "dblp", "gcn", "reuse", specs)
    assert [r["run_id"] for r in base] == ["a"]


def test_tier2_baseline_is_same_strategy():
    clean = [_t("a", strategy="bayesian"), _t("b", strategy="grid")]
    specs = [_t("r", strategy="bayesian", ablation=SPARSE, hp=HP_B)]
    base = stats._baseline(clean, "dblp", "gcn", "bayesian", specs)
    assert [r["run_id"] for r in base] == ["a"]


def test_tier2_comparison_table(fake_db, monkeypatch):
    monkeypatch.setattr(config, "TIER2_DATASET", "dblp")
    monkeypatch.setattr(config, "TIER2_ABLATION", "sparsify:0.5")
    monkeypatch.setattr(config, "TIER2_STRATEGY", "bayesian")
    stats.tier2_comparison()
    gcn = [l for l in fake_db if l.strip().startswith("gcn")]
    assert len(gcn) == 1
    assert stats.ms([0.80, 0.82, 0.84]) in gcn[0]       # clean
    assert stats.ms([0.70, 0.72]) in gcn[0]             # fixed (T1)
    assert stats.ms([0.76, 0.78]) in gcn[0]             # re-tuned (T2)