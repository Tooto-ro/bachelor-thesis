"""
main.py — CLI entry point. One invocation = one experiment cell.

Commands:
    train      run a hyperparameter search for (model, dataset, strategy, seed)
               -> winning model stored in the training table + checkpoint
    inference  run the profiled inference session on a completed training run,
               addressed either by the four cell flags or --run-id
    run        train, then immediately inference on the new run
    status     show the experiment matrix state from the DB (clean runs)

Examples:
    python main.py train     --model gcn --dataset dblp --strategy grid --seed 42
    python main.py inference --model gcn --dataset dblp --strategy grid --seed 42
    python main.py inference --run-id c066da18-0f29-42c7-b000-c80d45d1bcbe
    python main.py run       --model gcn --dataset dblp --strategy bayesian --seed 123
    python main.py run       --model gcn --dataset dblp --strategy reuse --seed 42 --device cpu
    python main.py status
    python main.py status    --dataset dblp

Notes:
    - train always trains: re-running a cell creates a second row (by design).
      inference errors on ambiguous cells and lists run_ids to pick from.
    - unimplemented models exit cleanly with a message (exit code 2).
    - --device auto|cuda|cpu picks the device per command (default auto =
      GPU if available). The device is stored with every run.
    - exit codes: 0 ok, 1 failure during execution, 2 invalid request.
"""

import sys
import argparse

import config
import db
from device import DEVICE_CHOICES


# ── helpers ────────────────────────────────────────────────────────────────────
def _implemented_models() -> list[str]:
    from training.search import MODEL_REGISTRY
    return list(MODEL_REGISTRY.keys())


def _check_model_implemented(model: str) -> bool:
    if model in _implemented_models():
        return True
    print(f"Model '{model}' is not implemented yet.")
    print(f"  implemented : {_implemented_models()}")
    print(f"  planned     : {[m for m in config.MODELS if m not in _implemented_models()]}")
    return False


def _cell_str(args) -> str:
    return f"({args.model}, {args.dataset}, {args.strategy}, seed {args.seed})"


# ── commands ───────────────────────────────────────────────────────────────────
def _train(args) -> tuple[int, str | None]:
    """Run the search for one cell. Returns (exit code, run_id or None)."""
    if not _check_model_implemented(args.model):
        return 2, None

    from training.search import run_search
    abl = f" ablation={args.ablation}" if args.ablation else ""
    print(f"TRAIN {_cell_str(args)}{abl}")
    try:
        run_id = run_search(args.model, args.dataset, args.strategy,
                            args.seed, ablation=args.ablation,
                            device=args.device)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 1, None
    except Exception as e:
        print(f"\nTraining failed: {e}")
        return 1, None

    row = db.get_training_run(run_id)
    print(f"\nCompleted: run_id={run_id}")
    print(f"  accuracy={row['accuracy']}  macro_f1={row['macro_f1']}")
    print(f"  winning config: {row['hyperparams']}")
    print(f"  search: {row['search_n_trials']} trials, "
          f"{row['search_total_energy_wh']} Wh, {row['search_total_time_s']} s")
    return 0, run_id


def cmd_train(args) -> int:
    rc, _ = _train(args)
    return rc


def _resolve_training_run(args) -> str | None:
    """Resolve the training run for inference. Returns run_id or None."""
    if args.run_id:
        row = db.get_training_run(args.run_id)
        if row is None:
            print(f"No training run with run_id {args.run_id}")
            return None
        if row["status"] != "completed":
            print(f"Training run {args.run_id} has status '{row['status']}', "
                  f"expected 'completed'")
            return None
        return args.run_id

    # resolve by cell flags
    missing = [f for f in ("model", "dataset", "strategy", "seed")
               if getattr(args, f) is None]
    if missing:
        print(f"inference needs either --run-id or all of "
              f"--model/--dataset/--strategy/--seed (missing: {missing})")
        return None

    rows = db.query_training_runs(
        model=args.model, dataset=args.dataset,
        search_strategy=args.strategy, seed=args.seed,
        status="completed",
    )
    # match the ablation spec: --ablation given -> that spec; absent -> clean
    if args.ablation:
        from experiments.ablations import parse_spec
        want = parse_spec(args.ablation)
        rows = [r for r in rows if r["ablation"] == want]
    else:
        rows = [r for r in rows if r["ablation"] is None]
    if not rows:
        print(f"No completed training run for {_cell_str(args)} — train it first.")
        return None
    if len(rows) > 1:
        print(f"Ambiguous: {len(rows)} completed training runs match {_cell_str(args)}:\n")
        for r in rows:
            print(f"  {r['run_id']}   created {r['created_at']:%Y-%m-%d %H:%M}   "
                  f"acc={r['accuracy']}")
        print(f"\nRe-run with:  python main.py inference --run-id <one of the above>")
        return None
    return str(rows[0]["run_id"])


def cmd_inference(args) -> int:
    run_id = _resolve_training_run(args)
    if run_id is None:
        return 2

    from evaluation.inference import run_inference
    print(f"INFERENCE on training run {run_id}")
    try:
        # --device auto = the device the model was trained on
        inference_id = run_inference(
            run_id, device=None if args.device == "auto" else args.device)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 1
    except Exception as e:
        print(f"\nInference failed: {e}")
        return 1

    row = db.get_inference_run(inference_id)
    print(f"\nCompleted: inference_id={inference_id}")
    print(f"  latency p50={row['latency_p50_ms']} ms  p95={row['latency_p95_ms']} ms")
    print(f"  throughput={row['throughput_nodes_per_s']} nodes/s  "
          f"energy={row['energy_wh']} Wh")
    return 0


def cmd_run(args) -> int:
    rc, run_id = _train(args)
    if rc != 0:
        return rc
    # inference on exactly the row this search created. Never look it up by
    # cell: parallel jobs share the results folder, and a lookup could pick
    # another job's run (e.g. the ablated run of the same cell).
    args.run_id = run_id
    return cmd_inference(args)


def cmd_status(args) -> int:
    datasets = [args.dataset] if args.dataset else config.DATASETS
    implemented = _implemented_models()

    for dataset in datasets:
        print(f"\n{'=' * 74}")
        print(f"  {dataset.upper()}")
        print(f"{'=' * 74}")
        header = f"  {'model':<11}{'strategy':<10}" + "".join(
            f"seed {s:<7}" for s in config.SEEDS)
        print(header)
        print(f"  {'-' * 70}")

        for model in config.MODELS:
            tag = "" if model in implemented else "  (not implemented)"
            for strategy in config.SEARCH_STRATEGIES:
                cells = []
                for seed in config.SEEDS:
                    # clean runs only: ablated runs share the cell flags
                    rows = [r for r in db.query_training_runs(
                                model=model, dataset=dataset,
                                search_strategy=strategy, seed=seed)
                            if r["ablation"] is None]
                    if not rows:
                        cells.append("-")
                        continue
                    newest = rows[0]
                    mark = {"completed": "OK", "failed": "FAIL",
                            "running": "RUN", "pending": "PEND"}[newest["status"]]
                    if newest["status"] == "completed":
                        n_inf = len(db.query_inference_runs(
                            training_run_id=str(newest["run_id"]),
                            status="completed"))
                        mark = f"OK+{n_inf}i" if n_inf else "OK"
                    if len(rows) > 1:
                        mark += f"({len(rows)})"
                    cells.append(mark)
                row_str = f"  {model:<11}{strategy:<10}" + "".join(
                    f"{c:<12}" for c in cells)
                print(row_str + tag if strategy == "grid" else row_str)

    print(f"\n  legend: OK done | OK+Ni done with N inference sessions | "
          f"FAIL | RUN | PEND | - missing | (N) N rows for cell\n")
    return 0


# ── argument parsing ───────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="main.py",
        description="GNN accuracy/energy benchmark — one invocation, one cell.")
    sub = p.add_subparsers(dest="command", required=True)

    def add_cell_flags(sp, required: bool):
        sp.add_argument("--model",    choices=config.MODELS, required=required)
        sp.add_argument("--dataset",  choices=config.DATASETS, required=required)
        sp.add_argument("--strategy", choices=config.ALL_STRATEGIES,
                        required=required)
        sp.add_argument("--seed",     type=int, required=required)
        sp.add_argument("--ablation", default=None,
                        help="ablation spec, e.g. 'sparsify:0.25' or "
                             "'remove_edge_type:author-paper'")
        sp.add_argument("--device", choices=DEVICE_CHOICES, default="auto",
                        help="auto (GPU if available) | cuda | cpu. For "
                             "inference, auto = the device the model was "
                             "trained on")

    sp_train = sub.add_parser("train", help="hyperparameter search for one cell")
    add_cell_flags(sp_train, required=True)
    sp_train.set_defaults(func=cmd_train)

    sp_inf = sub.add_parser("inference",
                            help="profiled inference on a completed run")
    add_cell_flags(sp_inf, required=False)
    sp_inf.add_argument("--run-id", default=None,
                        help="address a training run directly (needed when "
                             "a cell has multiple completed rows)")
    sp_inf.set_defaults(func=cmd_inference)

    sp_run = sub.add_parser("run", help="train then inference")
    add_cell_flags(sp_run, required=True)
    sp_run.set_defaults(func=cmd_run, run_id=None)

    sp_status = sub.add_parser("status", help="experiment matrix state")
    sp_status.add_argument("--dataset", choices=config.DATASETS, default=None)
    sp_status.set_defaults(func=cmd_status)

    return p


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())