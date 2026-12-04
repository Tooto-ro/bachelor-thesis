"""
evaluation/inference.py
Profiled inference on a trained model.

Flow (the DB is the source of truth for model reconstruction):
    run_inference(training_run_id)
        -> fetch training row (model name, dataset, winning hyperparams)
        -> rebuild the model architecture from hyperparams
        -> load the checkpoint  checkpoints/{run_id}.pt
        -> one warmup pass (not measured)
        -> one profiled session of synchronized full-graph forward passes:
             * latency: the first INFERENCE_RUNS passes -> p50/p95/mean,
               throughput (test nodes / p50); raw values kept as JSONB
             * energy: passes continue until the session has lasted at least
               INFERENCE_MIN_DURATION_S, so every model is measured over a
               long, comparable window; energy is reported for the whole
               session and per pass (energy_per_pass_wh)
        -> one row in the inference table

Latency = time of one full-graph forward pass (the model classifies all
nodes at once; throughput is expressed per TEST node since those are the
nodes being evaluated). Passes are not logged individually — the raw
latencies are stored in the row.

Usage:
    from evaluation.inference import run_inference
    inference_id = run_inference(training_run_id)
"""

import sys
import time
import traceback
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import torch

import config
from device import resolve_device
import db
from logger import Logger
from profiler import Profiler
from datasets.loader import load
from datasets.homogeneous import to_homogeneous_input
from datasets.relational import to_relational_input

# model name -> class (kept in sync with training/search.py)
from models.gcn import GCN
from models.graphsage import GraphSAGE
from models.gat import GAT
from models.rgcn import RGCN
from models.hgt import HGT
from models.simplehgn import SimpleHGN
from training.kge_trainer import (build_kge_model, KGEClassifier, MLP,
                                  KGE_MODEL_REGISTRY)
from datasets.kge import to_kge_input
from datasets.hetero import to_hetero_input
from experiments.ablations import apply_ablation

MODEL_REGISTRY = {
    "gcn":       GCN,
    "graphsage": GraphSAGE,
    "gat":       GAT,
    "rgcn":      RGCN,
    "hgt":       HGT,
    "simplehgn": SimpleHGN,
    **KGE_MODEL_REGISTRY,
}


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
        if "num_relations" in data:
            kwargs["num_relations"] = data["num_relations"]
    # model-specific extras stored in the winning hyperparams (e.g. GAT heads)
    for key in config.MODEL_SEARCH_EXTRAS.get(model_name, {}):
        if key in hp:
            kwargs[key] = hp[key]
    return cls(**kwargs)


def _move_to_device(data: dict, device) -> dict:
    """Tensors to device, including inside nested dicts (HGT's x_dict)."""
    moved = {}
    for k, v in data.items():
        if torch.is_tensor(v):
            moved[k] = v.to(device)
        elif isinstance(v, dict):
            moved[k] = {kk: (vv.to(device) if torch.is_tensor(vv) else vv)
                        for kk, vv in v.items()}
        else:
            moved[k] = v
    return moved


def run_inference(training_run_id: str, device=None) -> str:
    """
    Run the profiled inference session for a completed training run.
    Returns the inference_id of the stored row.

    device: "auto" | "cuda" | "cpu" | torch.device | None. None = the device
    the model was TRAINED on (so a CPU-trained model is also run on CPU).
    """
    # ── fetch the training row (source of truth) ───────────────────────────────
    training = db.get_training_run(training_run_id)
    if training is None:
        raise ValueError(f"No training run {training_run_id}")
    if training["status"] != "completed":
        raise ValueError(f"Training run {training_run_id} has status "
                         f"'{training['status']}', expected 'completed'")

    model_name   = training["model"]
    dataset_name = training["dataset"]
    hyperparams  = training["hyperparams"] or {}

    ckpt_path = Path(config.CHECKPOINT_DIR) / f"{training_run_id}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint missing: {ckpt_path}")

    if device is None:
        device = training.get("device") or "auto"
    if not isinstance(device, torch.device):
        device = resolve_device(device)

    inference_id = db.create_inference_run(training_run_id=training_run_id)
    logger = Logger(run_id=inference_id, model=model_name, dataset=dataset_name)
    db.update_inference_status(inference_id, "running")

    try:
        # ── rebuild model from DB hyperparams + checkpoint ─────────────────────
        # re-apply the SAME ablation the model was trained on
        data  = _prepare_data(model_name, dataset_name,
                              seed=training["seed"],
                              ablation_spec=training.get("ablation"))
        data  = _move_to_device(data, device)

        state = torch.load(ckpt_path, map_location=device, weights_only=False)

        if model_name in config.KGE_MODELS:
            # frozen embeddings + MLP head, wrapped so forward(data) works
            kge = build_kge_model(model_name, data, hyperparams)
            kge.load_state_dict(state["kge"])
            emb_dim = kge.entity_embedding.weight.shape[1]
            mlp = MLP(emb_dim,
                      hyperparams.get("mlp_hidden", 64),
                      data["num_classes"],
                      hyperparams.get("mlp_dropout", 0.5))
            mlp.load_state_dict(state["mlp"])
            model = KGEClassifier(kge, mlp,
                                  data["target_offset"], data["n_target"])
        else:
            model = _build_model(model_name, data, hyperparams)
            model.load_state_dict(state)

        model = model.to(device)
        model.eval()

        n_test_nodes = int(data["test_mask"].sum().item())

        # ── warmup pass (CUDA init, kernel compilation — not measured) ─────────
        with torch.no_grad():
            model(data)
        if device.type == "cuda":
            torch.cuda.synchronize()

        # ── measured session ───────────────────────────────────────────────────
        # Every pass is synchronized and timed. The first INFERENCE_RUNS
        # latencies feed the latency statistics; passes then continue until the
        # session lasts >= INFERENCE_MIN_DURATION_S (energy window).
        # The Profiler logs inference.started / inference.completed.
        n_latency    = config.INFERENCE_RUNS
        min_duration = config.INFERENCE_MIN_DURATION_S
        latencies_ms = []
        n_passes     = 0
        with Profiler(
            run_id        = inference_id,
            logger        = logger,
            phase         = "inference",
            extra_context = {
                "training_run_id": training_run_id,
                "n_passes":        n_latency,
                "min_duration_s":  min_duration,
                "n_test_nodes":    n_test_nodes,
            },
            device        = device,
        ) as prof:
            t_start = time.perf_counter()
            with torch.no_grad():
                while True:
                    t0 = time.perf_counter()
                    model(data)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    if n_passes < n_latency:
                        latencies_ms.append((t1 - t0) * 1000)
                    n_passes += 1
                    if n_passes >= n_latency and t1 - t_start >= min_duration:
                        break

        # ── aggregate ──────────────────────────────────────────────────────────
        lat = np.array(latencies_ms)
        latency_p50  = float(np.percentile(lat, 50))
        latency_p95  = float(np.percentile(lat, 95))
        latency_mean = float(lat.mean())
        # nodes evaluated per second, based on median pass time
        throughput   = n_test_nodes / (latency_p50 / 1000)

        energy_wh = prof.result.get("energy_wh")
        energy_per_pass_wh = (energy_wh / n_passes
                              if energy_wh is not None else None)

        metrics = {
            **prof.result,
            "energy_passes":          n_passes,
            "energy_per_pass_wh":     (round(energy_per_pass_wh, 12)
                                       if energy_per_pass_wh is not None
                                       else None),
            "latency_p50_ms":         round(latency_p50, 4),
            "latency_p95_ms":         round(latency_p95, 4),
            "latency_mean_ms":        round(latency_mean, 4),
            "raw_latencies_ms":       [round(x, 4) for x in latencies_ms],
            "throughput_nodes_per_s": round(throughput, 2),
        }
        db.store_inference_metrics(inference_id, metrics)
        db.update_inference_status(inference_id, "completed")

        logger.log("inference.summary", {
            "latency_p50_ms":         metrics["latency_p50_ms"],
            "latency_p95_ms":         metrics["latency_p95_ms"],
            "throughput_nodes_per_s": metrics["throughput_nodes_per_s"],
            "energy_wh":              metrics.get("energy_wh"),
            "energy_per_pass_wh":     metrics["energy_per_pass_wh"],
            "energy_passes":          n_passes,
            "energy_method":          metrics.get("energy_method"),
        })
        logger.flush()
        logger.close()
        return inference_id

    except KeyboardInterrupt:
        db.update_inference_status(inference_id, "failed",
                                   error_message="Interrupted by user")
        logger.log("inference.failed", {"error": "Interrupted by user"})
        logger.flush()
        logger.close()
        raise

    except Exception as e:
        db.update_inference_status(inference_id, "failed", error_message=str(e))
        logger.log("inference.failed", {
            "error": str(e), "traceback": traceback.format_exc(),
        })
        logger.flush()
        logger.close()
        raise