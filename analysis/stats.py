"""
analysis/stats.py
Aggregate statistics for the thesis — printed to terminal AND saved to
analysis/report.txt. All tables are mean ± sample std (ddof=1) over seeds.

Only runs from ONE environment are used (default vsc5, the experiment
environment), so laptop dev/smoke runs in the same database never mix in.
Override with the ANALYSIS_ENV environment variable, e.g. for a local check:
    $env:ANALYSIS_ENV="local"; python analysis/stats.py

Sections:
    1. Clean results per (model, dataset, strategy)
    2. Search cost comparison per strategy
    3. Inference metrics (+ energy per pass, training cost in passes)
    4. CO2 derivation (energy x PUE x carbon intensity)
    5. Ablation deltas vs clean baseline (Tier 1 + Tier 2)
    6. Tier 2 comparison: clean vs fixed config vs re-tuned

Usage:  python analysis/stats.py
"""

import os

import sys
from pathlib import Path
from collections import defaultdict

sys.path.append(str(Path(__file__).parent.parent))

import numpy as np

import config
from device import is_cpu_run
import db

OUT = Path(__file__).parent / "report.txt"
ENVIRONMENT = os.getenv("ANALYSIS_ENV", "vsc5")
_lines = []


def emit(s=""):
    print(s)
    _lines.append(s)


def ms(vals):
    """mean ± std string, tolerant of empty/None."""
    v = [x for x in vals if x is not None]
    if not v:
        return "-"
    if len(v) == 1:
        return f"{v[0]:.4f}"
    return f"{np.mean(v):.4f} ±{np.std(v, ddof=1):.4f}"   # sample std


def _training_runs():
    """Completed training runs of the analysed environment."""
    return [r for r in db.query_training_runs(status="completed")
            if r["environment"] == ENVIRONMENT]


def _clean(rows):
    """Clean GPU runs. CPU retrains are clean too, but kept apart: they are
    compared against the GPU runs, never pooled with them."""
    return [r for r in rows if r["ablation"] is None and not is_cpu_run(r)]


def _group(rows, *keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g


# ── 1. clean results ───────────────────────────────────────────────────────────
def clean_results():
    emit("=" * 78)
    emit(f"1. CLEAN RESULTS  (mean ± std over seeds, environment={ENVIRONMENT})")
    emit("=" * 78)
    rows = _clean(_training_runs())
    for key, rs in sorted(_group(rows, "dataset", "model",
                                 "search_strategy").items()):
        emit(f"\n  {' | '.join(str(k) for k in key)}  (n={len(rs)})")
        emit(f"    accuracy      : {ms([r['accuracy'] for r in rs])}")
        emit(f"    macro_f1      : {ms([r['macro_f1'] for r in rs])}")
        emit(f"    energy_wh     : {ms([r['energy_wh'] for r in rs])}")
        emit(f"    time_s        : {ms([r['wall_time_s'] for r in rs])}")
        emit(f"    peak_vram_mb  : {ms([r['peak_vram_mb'] for r in rs])}")
        emit(f"    conv_epoch    : {ms([r['convergence_epoch'] for r in rs])}")
        emit(f"    num_params    : {rs[0]['num_params']}")


# ── 2. search cost ─────────────────────────────────────────────────────────────
def search_cost():
    emit("\n" + "=" * 78)
    emit("2. SEARCH COST per strategy  (mean ± std over seeds)")
    emit("=" * 78)
    rows = [r for r in _clean(_training_runs())
            if r["search_strategy"] in config.SEARCH_STRATEGIES]
    by = _group(rows, "dataset", "model", "search_strategy")
    for (ds, model, strat), rs in sorted(by.items()):
        e = [r["search_total_energy_wh"] for r in rs]
        t = [r["search_total_time_s"] for r in rs]
        n = [r["search_n_trials"] for r in rs]
        emit(f"  {ds} | {model} | {strat:<9} trials={ms(n):<16} "
             f"energy_wh={ms(e):<20} time_s={ms(t)}")

    # headline ratios vs grid where present
    for (ds, model), _ in _group(rows, "dataset", "model").items():
        strats = {s: [r["search_total_energy_wh"]
                      for r in by.get((ds, model, s), [])]
                  for s in config.SEARCH_STRATEGIES}
        if strats.get("grid") and any(strats[s] for s in ("random", "bayesian")):
            g = np.mean(strats["grid"])
            for s in ("random", "bayesian"):
                if strats[s]:
                    emit(f"    -> {ds}/{model}: grid used "
                         f"{g / np.mean(strats[s]):.2f}x the energy of {s}")


# ── 3. inference ───────────────────────────────────────────────────────────────
def inference_stats():
    emit("\n" + "=" * 78)
    emit("3. INFERENCE  (mean ± std over sessions of clean models)")
    emit("=" * 78)
    infs = db.query_inference_runs(status="completed")
    joined = []
    for i in infs:
        t = db.get_training_run(str(i["training_run_id"]))
        if (t and t["status"] == "completed" and t["ablation"] is None
                and t["environment"] == ENVIRONMENT and not is_cpu_run(t)):
            joined.append((t, i))
    for (ds, model, strat), pairs in sorted(
            _group([{"dataset": t["dataset"], "model": t["model"],
                     "search_strategy": t["search_strategy"],
                     "t": t, "i": i} for t, i in joined],
                   "dataset", "model", "search_strategy").items()):
        ts = [p["t"] for p in pairs]; irows = [p["i"] for p in pairs]
        emit(f"\n  {ds} | {model} | {strat}  (n={len(irows)})")
        emit(f"    latency_p50_ms: {ms([i['latency_p50_ms'] for i in irows])}")
        emit(f"    latency_p95_ms: {ms([i['latency_p95_ms'] for i in irows])}")
        emit(f"    throughput/s  : {ms([i['throughput_nodes_per_s'] for i in irows])}")
        emit(f"    energy/pass_wh: {ms([i['energy_per_pass_wh'] for i in irows])}")
        emit(f"    peak_vram_mb  : {ms([i['peak_vram_mb'] for i in irows])}")
        # the session energy covers a >= 60 s window, so it is not comparable
        # to training; per pass it is: how many full-graph inference passes
        # cost as much energy as training the final model / the whole search
        per_train = [t["energy_wh"] / i["energy_per_pass_wh"]
                     for t, i in zip(ts, irows)
                     if i["energy_per_pass_wh"] and t["energy_wh"]]
        per_search = [t["search_total_energy_wh"] / i["energy_per_pass_wh"]
                      for t, i in zip(ts, irows)
                      if i["energy_per_pass_wh"] and t["search_total_energy_wh"]]
        emit(f"    passes = training energy: {ms(per_train)}")
        emit(f"    passes = search energy  : {ms(per_search)}")


# ── 4. co2 ─────────────────────────────────────────────────────────────────────
def co2():
    emit("\n" + "=" * 78)
    emit("4. CO2 (derived: energy_wh x PUE x carbon_intensity)")
    emit("=" * 78)
    rows = _training_runs()
    for env, rs in sorted(_group(rows, "environment").items()):   # = ENVIRONMENT
        env = env[0]
        cfg = config.ENVIRONMENTS.get(env)
        if cfg is None:
            emit(f"  {env}: not in config.ENVIRONMENTS — skipped")
            continue
        total_e = sum(r["search_total_energy_wh"] or r["energy_wh"] or 0
                      for r in rs)
        co2_g = total_e * cfg["pue"] * cfg["carbon_intensity"]
        emit(f"  {env}: {len(rs)} runs | total search energy "
             f"{total_e:.3f} Wh | PUE {cfg['pue']} | "
             f"CI {cfg['carbon_intensity']} gCO2/Wh | "
             f"=> {co2_g:.2f} g CO2eq")


# ── 5. ablations ───────────────────────────────────────────────────────────────
def _baseline(clean, ds, model, strat, specs):
    """Clean runs an ablation is compared against.
    Tier 1 (reuse): the clean runs with the borrowed config.
    Tier 2 (search): the clean runs of the same search strategy."""
    cell = [r for r in clean if r["dataset"] == ds and r["model"] == model]
    if strat == "reuse":
        hp = specs[0]["hyperparams"]
        return [r for r in cell if r["hyperparams"] == hp]
    return [r for r in cell if r["search_strategy"] == strat]



def ablation_deltas():
    emit("\n" + "=" * 78)
    emit("5. ABLATION DELTAS vs clean baseline  (mean ± std over seeds)")
    emit("=" * 78)
    rows = _training_runs()
    abl  = [r for r in rows if r["ablation"] is not None]
    if not abl:
        emit("  (no ablation runs)")
        return

    for (ds, model), rs in sorted(_group(abl, "dataset", "model").items()):
        # baseline: clean rows with the same hyperparams as the reused config
        # (fallback: all clean rows for the cell)
        for (spec_key, strat), specs in sorted(_group(
                [{"dataset": r["dataset"], "model": r["model"],
                  "spec": f"{r['ablation']['type']}:{r['ablation']['arg']}",
                  "search_strategy": r["search_strategy"], **r} for r in rs],
                "spec", "search_strategy").items()):
            base = _baseline(_clean(rows), ds, model, strat, specs)
            if not base:
                emit(f"  {ds} | {model} | {spec_key}: no clean baseline")
                continue
            b_acc = np.mean([r["accuracy"] for r in base])
            b_f1  = np.mean([r["macro_f1"] for r in base])
            b_e   = np.mean([r["energy_wh"] for r in base])
            d_acc = [r["accuracy"] - b_acc for r in specs]
            d_f1  = [r["macro_f1"] - b_f1 for r in specs]
            d_e   = [r["energy_wh"] - b_e for r in specs]
            tier  = "T1" if strat == "reuse" else "T2"
            emit(f"  {ds} | {model} | [{tier}] {spec_key:<32} "
                 f"d_acc={ms(d_acc):<20} d_f1={ms(d_f1):<20} "
                 f"d_energy_wh={ms(d_e)}")


# ── 6. tier 2 comparison ───────────────────────────────────────────────────────
def tier2_comparison():
    """Per model on the Tier-2 dataset: clean (same search strategy) vs the
    Tier-1 run of the same ablation (fixed clean config) vs Tier 2
    (re-tuned on the ablated graph). Re-tuned ~ fixed -> Tier 1 is
    trustworthy for that model; re-tuned clearly higher -> Tier 1 overstates
    the loss."""
    emit("\n" + "=" * 78)
    emit(f"6. TIER 2: clean vs fixed vs re-tuned  ({config.TIER2_DATASET}, "
         f"{config.TIER2_ABLATION}, macro-F1, mean ± std over seeds)")
    emit("=" * 78)
    kind, arg = config.TIER2_ABLATION.split(":", 1)   # same shape as parse_spec
    spec = {"type": kind, "arg": arg}
    rows = [r for r in _training_runs() if r["dataset"] == config.TIER2_DATASET]
    emit(f"  {'model':<11}{'clean':<22}{'fixed (T1)':<22}{'re-tuned (T2)':<22}")
    for model in config.MODELS:
        mine  = [r for r in rows if r["model"] == model]
        clean = [r["macro_f1"] for r in mine if r["ablation"] is None
                 and r["search_strategy"] == config.TIER2_STRATEGY]
        fixed = [r["macro_f1"] for r in mine if r["ablation"] == spec
                 and r["search_strategy"] == "reuse"]
        tuned = [r["macro_f1"] for r in mine if r["ablation"] == spec
                 and r["search_strategy"] == config.TIER2_STRATEGY]
        if clean or fixed or tuned:
            emit(f"  {model:<11}{ms(clean):<22}{ms(fixed):<22}{ms(tuned):<22}")


if __name__ == "__main__":
    emit(f"environment: {ENVIRONMENT}")
    for fn in [clean_results, search_cost, inference_stats, co2,
               ablation_deltas, tier2_comparison]:
        fn()
    OUT.write_text("\n".join(_lines), encoding="utf-8")
    print(f"\nSaved: {OUT}")