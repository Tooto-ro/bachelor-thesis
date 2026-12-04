"""
training/search.py
Hyperparameter search — executes one cell of the experiment matrix:
(model, dataset, strategy, seed) -> one winning trained model.

Strategies:
    grid     — every combination of the search space
    random   — RANDOM_SEARCH_TRIALS DISTINCT combinations, sampled without
               replacement from the grid (seeded; capped at the grid size)
    bayesian — BAYESIAN_SEARCH_TRIALS Optuna TPE suggestions (in-memory
               study: one search per job, no shared storage needed).
               A config TPE suggests again is answered from a cache, not
               retrained, so it costs no energy.

Each trial is a FULL training via train_model(). The trial with the best
validation macro-F1 wins: its checkpoint and metrics become the final
result stored in the training table, together with the aggregate cost of
the whole search (search_total_energy_wh / _cpu_energy_wh / _time_s /
_n_trials).
search_n_trials counts the configs actually trained (bayesian repeats are
not counted, and neither are failed trials).

Error handling (two levels):
    trial-level  — a failing trial (e.g. CUDA OOM) is logged as a
                   search.trial event with status=failed and skipped;
                   the search continues. KeyboardInterrupt is NOT caught
                   here — it escapes to the search level.
    search-level — any failure of the search itself (data loading, all
                   trials failed, Ctrl+C) marks the DB row failed with
                   the error message, logs search.failed, and re-raises.

Usage:
    from training.search import run_search
    run_id = run_search("gcn", "dblp", "grid", 42)
"""

import sys
import itertools
import random as pyrandom
import time
import traceback
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import torch

import config
from device import resolve_device, is_cpu_run
import db
from logger import Logger
from training.trainer import train_model
from datasets.loader import load
from datasets.homogeneous import to_homogeneous_input
from datasets.relational import to_relational_input

# model name -> class. Grows as models are implemented.
from models.gcn import GCN
from models.graphsage import GraphSAGE
from models.gat import GAT
from models.rgcn import RGCN
from models.hgt import HGT
from models.simplehgn import SimpleHGN
from training.kge_trainer import (train_kge_model, build_kge_model,
                                  KGE_MODEL_REGISTRY)
from datasets.kge import to_kge_input
from datasets.hetero import to_hetero_input
from experiments.ablations import parse_spec, apply_ablation

MODEL_REGISTRY = {
    "gcn":       GCN,
    "graphsage": GraphSAGE,
    "gat":       GAT,
    "rgcn":      RGCN,
    "hgt":       HGT,
    "simplehgn": SimpleHGN,
    **KGE_MODEL_REGISTRY,     # transe / distmult / complex (trained via
                              # train_kge_model, dispatched in run_trial)
}


# ── data preparation per model family ──────────────────────────────────────────
def _prepare_data(model_name: str, dataset_name: str, seed: int = 42,
                  ablation_spec: dict = None) -> dict:
    result = load(dataset_name)
    if ablation_spec:
        apply_ablation(result, ablation_spec, seed=seed)
    if model_name in config.HOMOGENEOUS_MODELS:
        return to_homogeneous_input(result)
    if model_name in config.RELATIONAL_MODELS:
        return to_relational_input(result)
    if model_name in config.HETERO_MODELS:
        return to_hetero_input(result)
    if model_name in config.KGE_MODELS:
        return to_kge_input(result, seed=seed)
    raise ValueError(f"Unknown model family for '{model_name}'")


def _build_model(model_name: str, data: dict, hp: dict):
    cls = MODEL_REGISTRY.get(model_name)
    if cls is None:
        raise ValueError(f"Model '{model_name}' not in MODEL_REGISTRY "
                         f"(implemented: {list(MODEL_REGISTRY)})")
    if model_name in config.HETERO_MODELS:
        # native-hetero constructor: per-type dims + metadata, no in_dim
        kwargs = dict(
            feat_dims  = data["feat_dims"],
            hidden_dim = hp.get("hidden_dim", 64),
            out_dim    = data["num_classes"],
            metadata   = data["metadata"],
            target     = data["target"],
            num_layers = hp.get("num_layers", 2),
            dropout    = hp.get("dropout", 0.5),
        )
    else:
        kwargs = dict(
            in_dim     = data["d_max"],
            hidden_dim = hp.get("hidden_dim", 64),
            out_dim    = data["num_classes"],
            num_layers = hp.get("num_layers", 2),
            dropout    = hp.get("dropout", 0.5),
        )
        if "num_relations" in data:          # relational models need it
            kwargs["num_relations"] = data["num_relations"]
    # model-specific searchable extras (e.g. GAT heads)
    for key in config.MODEL_SEARCH_EXTRAS.get(model_name, {}):
        if key in hp:
            kwargs[key] = hp[key]
    return cls(**kwargs)


# ── config generation per strategy ─────────────────────────────────────────────
def _grid_configs(space: dict) -> list[dict]:
    keys, values = zip(*space.items())
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def _random_configs(space: dict, n: int, seed: int) -> list[dict]:
    """n distinct configs sampled without replacement from the full grid
    (all of them if the grid is smaller than n). Same seed -> same list."""
    rng = pyrandom.Random(seed)
    grid = _grid_configs(space)
    return rng.sample(grid, min(n, len(grid)))


def _config_key(hp: dict) -> tuple:
    """Hashable identity of a config (for detecting repeated suggestions)."""
    return tuple(sorted(hp.items()))


def _best_clean_config(model_name: str, dataset_name: str) -> dict:
    """Winning hyperparams of the best clean (non-ablated) completed run
    for this (model, dataset), selected by validation macro-F1."""
    # only real search winners on GPU: never another reuse run, never a
    # CPU retrain (those are clean too, but borrowed configs, not searched)
    rows = [r for r in db.query_training_runs(
                model=model_name, dataset=dataset_name, status="completed")
            if r["ablation"] is None and r["hyperparams"]
            and r["search_strategy"] in config.SEARCH_STRATEGIES
            and not is_cpu_run(r)
            and r.get("val_macro_f1") is not None]
    if not rows:
        raise ValueError(
            f"reuse needs a completed clean run with val_macro_f1 for "
            f"({model_name}, {dataset_name}) — run a search first")
    best = max(rows, key=lambda r: r["val_macro_f1"])
    return best["hyperparams"]


# ── the search ─────────────────────────────────────────────────────────────────
def run_search(model_name: str, dataset_name: str,
               strategy: str, seed: int, ablation: str = None,
               device: str = "auto") -> str:
    """
    Run one full hyperparameter search (or, for strategy='reuse', a single
    training with the best-val clean winner's config). `ablation` is an
    optional spec string like 'sparsify:0.25' applied to the graph after
    loading. `device` is "auto" | "cuda" | "cpu" (see device.py).
    Returns the run_id of the winning training row.
    """
    if strategy not in config.ALL_STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}', "
                         f"choose from {config.ALL_STRATEGIES}")
    ablation_spec = parse_spec(ablation) if ablation else None

    device = resolve_device(device)

    # one DB row for the whole search; its final content = the winner
    run_id = db.create_training_run(
        model=model_name, dataset=dataset_name,
        search_strategy=strategy, seed=seed,
        ablation=ablation_spec,
    )
    logger = Logger(run_id=run_id, model=model_name, dataset=dataset_name)
    db.update_training_status(run_id, "running")

    ckpt_dir = Path(config.CHECKPOINT_DIR)

    try:
        torch.manual_seed(seed)
        data = _prepare_data(model_name, dataset_name, seed=seed,
                             ablation_spec=ablation_spec)
        if model_name in config.KGE_MODELS:
            base_space = config.KGE_SEARCH_SPACE
        else:
            base_space = config.GNN_SEARCH_SPACE
        space = {**base_space,
                 **config.MODEL_SEARCH_EXTRAS.get(model_name, {})}

        logger.log("search.started", {
            "strategy": strategy, "seed": seed, "space": {
                k: v for k, v in space.items()
            },
        })

        best = {
            "score":   -1.0,      # val macro-F1 of the best trial
            "trial":   None,
            "config":  None,
            "metrics": None,
        }
        total_energy_wh = 0.0
        total_cpu_wh    = 0.0       # stays 0.0 where RAPL is unavailable
        total_time_s    = 0.0
        n_trials_run    = 0

        def run_trial(trial_idx: int, hp: dict) -> float | None:
            """Train one config fully. Returns val macro-F1 or None on failure."""
            nonlocal total_energy_wh, total_cpu_wh, total_time_s, n_trials_run
            trial_id = f"{run_id}_trial_{trial_idx:03d}"
            torch.manual_seed(seed)              # same init for every config
            try:
                if model_name in config.KGE_MODELS:
                    model   = build_kge_model(model_name, data, hp)
                    metrics = train_kge_model(model, data, hyperparams=hp,
                                              run_id=trial_id, logger=None,
                                              device=device)
                else:
                    model   = _build_model(model_name, data, hp)
                    metrics = train_model(model, data, hyperparams=hp,
                                          run_id=trial_id, logger=None,
                                          device=device)
            except KeyboardInterrupt:
                raise                             # escapes to search level
            except Exception as e:
                logger.log("search.trial", {
                    "trial": trial_idx, "config": hp,
                    "status": "failed", "error": str(e),
                })
                return None

            n_trials_run    += 1
            total_energy_wh += metrics.get("energy_wh") or 0.0
            total_cpu_wh    += metrics.get("cpu_energy_wh") or 0.0
            total_time_s    += metrics.get("wall_time_s") or 0.0
            score = metrics.get("val_macro_f1") or 0.0

            logger.log("search.trial", {
                "trial": trial_idx, "config": hp, "status": "completed",
                "val_macro_f1": score,
                "val_accuracy": metrics.get("val_accuracy"),
                "energy_wh":    metrics.get("energy_wh"),
            })

            if score > best["score"]:
                best.update(score=score, trial=trial_idx,
                            config=hp, metrics=metrics)
            return score

        # ── dispatch by strategy ───────────────────────────────────────────────
        if strategy == "reuse":
            hp = _best_clean_config(model_name, dataset_name)
            logger.log("search.trial", {"trial": 0, "config": hp,
                                        "status": "reused_config"})
            run_trial(0, hp)

        elif strategy == "grid":
            for i, hp in enumerate(_grid_configs(space)):
                run_trial(i, hp)

        elif strategy == "random":
            for i, hp in enumerate(_random_configs(
                    space, config.RANDOM_SEARCH_TRIALS, seed)):
                run_trial(i, hp)

        elif strategy == "bayesian":
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)

            study = optuna.create_study(
                study_name = f"{model_name}-{dataset_name}-{seed}-{run_id[:8]}",
                direction  = "maximize",
                sampler    = optuna.samplers.TPESampler(seed=seed),
            )

            # TPE may suggest a config it has already tried: answer repeats
            # from this cache instead of retraining (no energy spent).
            seen = {}                             # config key -> score / None
            n_duplicates = 0

            def objective(trial: "optuna.Trial") -> float:
                nonlocal n_duplicates
                hp = {k: trial.suggest_categorical(k, v)
                      for k, v in space.items()}
                key = _config_key(hp)
                if key in seen:
                    n_duplicates += 1
                    score = seen[key]
                    logger.log("search.trial", {
                        "trial": trial.number, "config": hp,
                        "status": "duplicate", "val_macro_f1": score,
                    })
                else:
                    score = run_trial(trial.number, hp)
                    seen[key] = score
                if score is None:
                    raise optuna.TrialPruned()    # failed trial: prune, continue
                return score

            study.optimize(objective, n_trials=config.BAYESIAN_SEARCH_TRIALS)
            logger.log("search.bayesian_summary", {
                "suggestions": config.BAYESIAN_SEARCH_TRIALS,
                "distinct_configs": len(seen),
                "duplicates": n_duplicates,
            })

        # ── conclude ───────────────────────────────────────────────────────────
        if best["config"] is None:
            raise RuntimeError(f"All {n_trials_run or 'attempted'} trials failed "
                               f"— no winning model")

        # promote winner's checkpoint to the final run_id, delete losers
        winner_ckpt = ckpt_dir / f"{run_id}_trial_{best['trial']:03d}.pt"
        final_ckpt  = ckpt_dir / f"{run_id}.pt"
        if winner_ckpt.exists():
            winner_ckpt.replace(final_ckpt)
        for leftover in ckpt_dir.glob(f"{run_id}_trial_*.pt"):
            leftover.unlink()

        # store the winner + aggregate search cost
        db.set_training_hyperparams(run_id, best["config"])
        db.store_training_metrics(run_id, {
            **best["metrics"],
            "search_total_energy_wh":     round(total_energy_wh, 6),
            "search_total_cpu_energy_wh": round(total_cpu_wh, 6),
            "search_total_time_s":        round(total_time_s, 4),
            "search_n_trials":        n_trials_run,
        })
        db.update_training_status(run_id, "completed")

        logger.log("search.completed", {
            "winner_trial":  best["trial"],
            "winner_config": best["config"],
            "val_macro_f1":  best["score"],
            "test_accuracy": best["metrics"].get("accuracy"),
            "search_total_energy_wh": round(total_energy_wh, 6),
            "search_n_trials": n_trials_run,
        })
        # the winner's full per-epoch curve (loss/val_loss/lr) in ONE event —
        # losers' histories are discarded
        logger.log("training.history", {
            "trial":   best["trial"],
            "config":  best["config"],
            "history": best["metrics"].get("history", []),
        })
        logger.flush()
        logger.close()
        return run_id

    except KeyboardInterrupt:
        db.update_training_status(run_id, "failed",
                                  error_message="Interrupted by user")
        logger.log("search.failed", {"error": "Interrupted by user"})
        logger.flush()
        logger.close()
        raise

    except Exception as e:
        db.update_training_status(run_id, "failed", error_message=str(e))
        logger.log("search.failed", {
            "error": str(e), "traceback": traceback.format_exc(),
        })
        logger.flush()
        logger.close()
        raise