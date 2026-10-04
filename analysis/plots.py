"""
analysis/plots.py
Paper-quality figures from the training/inference tables and MinIO logs.

Output layout — one folder per dataset, fixed figure names inside:

    analysis/plots/
        dblp/
            metagraph.png            dataset schema (node/edge types)
            pareto.png               accuracy vs training energy scatter
            trajectory_trials.png    best val macro-F1 vs trial number
            trajectory_energy.png    best val macro-F1 vs cumulative energy
            heatmap_lr_hidden.png    lr x hidden_dim sensitivity (grid trials)
            curves_loss.png          winner training curves (val loss / epoch)
            lr_decay.png             winner LR decay staircases
            latency.png              inference latency box plots
        acm/  ...
        imdb/ ...

Figure groups (CLI names):
    metagraph | pareto | trajectory | heatmap | curves | latency

Usage:
    python analysis/plots.py                  # all figures
    python analysis/plots.py pareto latency   # subset

Notes:
    - curves/lr_decay need the training.history event (logged for runs made
      after the winner-history change; older runs are skipped silently).
    - trajectory/heatmap/curves fetch logs from MinIO — a few seconds per run.
"""

import sys
import json
import os
from pathlib import Path
from collections import defaultdict

sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dotenv import load_dotenv
load_dotenv()

import config
import db

PLOT_ROOT = Path(__file__).parent / "plots"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "font.size":        11,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.alpha":         0.25,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
})

STRATEGY_COLOR  = {"grid": "#4C72B0", "random": "#DD8452",
                   "bayesian": "#55A868", "reuse": "#8C8C8C"}
STRATEGY_MARKER = {"grid": "o", "random": "s", "bayesian": "^", "reuse": "D"}
DATASET_COLOR   = {"dblp": "#4C72B0", "acm": "#DD8452",
                   "imdb": "#55A868"}

def _model_colors(models):
    cmap = plt.cm.tab10
    return {m: cmap(i % 10) for i, m in enumerate(sorted(models))}


def _dir(dataset: str) -> Path:
    d = PLOT_ROOT / dataset
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save(fig, dataset: str, name: str):
    path = _dir(dataset) / name
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved: {path}")


# ── MinIO log access ───────────────────────────────────────────────────────────
def _s3():
    import boto3                               # only for LOG_BACKEND=s3
    return boto3.client(
        "s3",
        endpoint_url          = config.S3_ENDPOINT_URL,
        aws_access_key_id     = os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key = os.getenv("AWS_SECRET_ACCESS_KEY"),
        region_name           = config.AWS_REGION,
    )


def fetch_run_events(model: str, dataset: str, run_id: str,
                     event_type: str = None) -> list[dict]:
    """Fetch all log events of a run, sorted by seq. Reads the local log
    folder (LOG_BACKEND=local) or S3/MinIO (LOG_BACKEND=s3)."""
    if config.LOG_BACKEND != "s3":
        run_dir = Path(config.LOG_DIR) / model / dataset / run_id
        events  = []
        for p in run_dir.glob("*.json"):
            with open(p, encoding="utf-8") as f:
                ev = json.load(f)
            if event_type is None or ev.get("event_type") == event_type:
                events.append(ev)
        events.sort(key=lambda e: e.get("seq", 0))
        return events

    s3     = _s3()
    prefix = f"logs/{model}/{dataset}/{run_id}/"
    events = []
    token  = None
    while True:
        kwargs = dict(Bucket=config.S3_BUCKET, Prefix=prefix)
        if token:
            kwargs["ContinuationToken"] = token
        resp = s3.list_objects_v2(**kwargs)
        for obj in resp.get("Contents", []):
            body  = s3.get_object(Bucket=config.S3_BUCKET,
                                  Key=obj["Key"])["Body"].read()
            event = json.loads(body)
            if event_type is None or event.get("event_type") == event_type:
                events.append(event)
        if not resp.get("IsTruncated"):
            break
        token = resp.get("NextContinuationToken")
    events.sort(key=lambda e: e.get("seq", 0))
    return events


def _completed_runs(clean_only=True):
    rows = db.query_training_runs(status="completed")
    if clean_only:
        rows = [r for r in rows if r["ablation"] is None]
    return rows


# ── metagraph ──────────────────────────────────────────────────────────────────
def plot_metagraph(datasets=None):
    """Schema diagram per dataset: node types + labeled edge types."""
    import networkx as nx
    from datasets.loader import load, LOADERS

    for name in (datasets or list(LOADERS.keys())):
        try:
            result = load(name)
        except Exception as e:
            print(f"metagraph: skipping {name} ({e})")
            continue
        data   = result["data"]
        target = result["target"]

        G = nx.MultiDiGraph()
        for nt in data.node_types:
            G.add_node(nt, count=data[nt].num_nodes)
        for (src, rel, dst) in data.edge_types:
            G.add_edge(src, dst, label=rel)

        pos    = nx.circular_layout(G)
        fig, ax = plt.subplots(figsize=(7, 6))
        sizes  = [1200 + 400 * np.log10(G.nodes[n]["count"] + 1)
                  for n in G.nodes]
        colors = ["#C44E52" if n == target else "#4C72B0" for n in G.nodes]
        nx.draw_networkx_nodes(G, pos, node_size=sizes, node_color=colors,
                               alpha=0.85, ax=ax)
        nx.draw_networkx_labels(
            G, pos, ax=ax, font_color="white", font_weight="bold",
            labels={n: f"{n}\n{G.nodes[n]['count']:,}" for n in G.nodes},
            font_size=8)
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="gray",
                               connectionstyle="arc3,rad=0.12",
                               arrows=True, arrowsize=14, alpha=0.6)
        edge_labels = {(u, v): d["label"] for u, v, d in G.edges(data=True)}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels,
                                     font_size=7, ax=ax, label_pos=0.4)
        ax.set_title(f"{name.upper()} — schema (red = target node type)")
        ax.axis("off")
        _save(fig, name, "metagraph.png")


# ── pareto ─────────────────────────────────────────────────────────────────────
def plot_pareto():
    """Accuracy vs training energy. One point per completed training run."""
    by_dataset = defaultdict(list)
    for r in _completed_runs():
        if r["accuracy"] is not None and r["energy_wh"] is not None:
            by_dataset[r["dataset"]].append(r)
    if not by_dataset:
        print("pareto: no completed training runs — skipped")
        return

    for dataset, runs in by_dataset.items():
        fig, ax = plt.subplots(figsize=(7, 5))
        for r in runs:
            strat = r["search_strategy"]
            ax.scatter(r["energy_wh"], r["accuracy"],
                       color=STRATEGY_COLOR.get(strat, "gray"),
                       marker=STRATEGY_MARKER.get(strat, "o"),
                       s=90, alpha=0.85, edgecolors="black", linewidths=0.6,
                       label=strat)
            ax.annotate(f"s{r['seed']}", (r["energy_wh"], r["accuracy"]),
                        textcoords="offset points", xytext=(6, 4), fontsize=8)
        handles, labels = ax.get_legend_handles_labels()
        seen = dict(zip(labels, handles))
        ax.legend(seen.values(), seen.keys(), title="strategy", frameon=True)
        ax.set_xlabel("Training energy of winning model (Wh)")
        ax.set_ylabel("Test accuracy")
        ax.set_title(f"{dataset.upper()} — accuracy vs training energy")
        _save(fig, dataset, "pareto.png")


# ── trajectory ─────────────────────────────────────────────────────────────────
def plot_trajectory():
    """Best-so-far val macro-F1 vs trial index and vs cumulative energy."""
    by_cell = defaultdict(list)
    for r in _completed_runs():
        events = fetch_run_events(r["model"], r["dataset"],
                                  str(r["run_id"]), "search.trial")
        trials = [e for e in events if e.get("status") == "completed"]
        if trials:
            by_cell[(r["dataset"], r["search_strategy"])].append(trials)
    if not by_cell:
        print("trajectory: no search.trial events found — skipped")
        return

    for dataset in sorted({d for d, _ in by_cell}):
        for xmode, xlabel, fname in [
            ("trial",  "Trial number",                  "trajectory_trials.png"),
            ("energy", "Cumulative search energy (Wh)", "trajectory_energy.png"),
        ]:
            fig, ax = plt.subplots(figsize=(7, 5))
            for strategy in config.SEARCH_STRATEGIES:
                for series in by_cell.get((dataset, strategy), []):
                    best, xs, ys, cum_e = -1, [], [], 0.0
                    for i, t in enumerate(series):
                        cum_e += t.get("energy_wh") or 0.0
                        best   = max(best, t.get("val_macro_f1") or 0.0)
                        xs.append(i + 1 if xmode == "trial" else cum_e)
                        ys.append(best)
                    ax.plot(xs, ys, color=STRATEGY_COLOR[strategy],
                            alpha=0.75, linewidth=1.8, label=strategy)
            handles, labels = ax.get_legend_handles_labels()
            seen = dict(zip(labels, handles))
            ax.legend(seen.values(), seen.keys(), title="strategy")
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Best validation macro-F1 so far")
            ax.set_title(f"{dataset.upper()} — search progress")
            _save(fig, dataset, fname)


# ── heatmap ────────────────────────────────────────────────────────────────────
def plot_heatmap():
    """lr x hidden_dim heatmap of mean val macro-F1 across grid trials."""
    by_dataset = defaultdict(list)
    for r in db.query_training_runs(search_strategy="grid", status="completed"):
        events = fetch_run_events(r["model"], r["dataset"],
                                  str(r["run_id"]), "search.trial")
        by_dataset[r["dataset"]].extend(
            e for e in events if e.get("status") == "completed")
    if not by_dataset:
        print("heatmap: no grid trials found — skipped")
        return

    for dataset, trials in by_dataset.items():
        if not trials:
            continue
        lrs     = sorted({t["config"]["lr"] for t in trials})
        hiddens = sorted({t["config"]["hidden_dim"] for t in trials})
        grid    = np.full((len(lrs), len(hiddens)), np.nan)
        for i, lr in enumerate(lrs):
            for j, h in enumerate(hiddens):
                vals = [t["val_macro_f1"] for t in trials
                        if t["config"]["lr"] == lr
                        and t["config"]["hidden_dim"] == h
                        and t.get("val_macro_f1") is not None]
                if vals:
                    grid[i, j] = np.mean(vals)

        fig, ax = plt.subplots(figsize=(6, 4.5))
        im = ax.imshow(grid, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(hiddens)), [str(h) for h in hiddens])
        ax.set_yticks(range(len(lrs)), [f"{lr:g}" for lr in lrs])
        ax.set_xlabel("hidden_dim")
        ax.set_ylabel("learning rate")
        ax.set_title(f"{dataset.upper()} — mean val macro-F1 (grid trials)")
        for i in range(len(lrs)):
            for j in range(len(hiddens)):
                if not np.isnan(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:.3f}", ha="center",
                            va="center", fontsize=9,
                            color="white" if grid[i, j] < np.nanmean(grid)
                            else "black")
        fig.colorbar(im, ax=ax, label="val macro-F1")
        ax.grid(False)
        _save(fig, dataset, "heatmap_lr_hidden.png")


# ── curves (winner training history) ───────────────────────────────────────────
def plot_curves():
    """Winner val-loss curves and LR staircases from training.history events."""
    by_dataset = defaultdict(list)   # dataset -> [(strategy, seed, history)]
    for r in _completed_runs():
        events = fetch_run_events(r["model"], r["dataset"],
                                  str(r["run_id"]), "training.history")
        if events and events[-1].get("history"):
            by_dataset[r["dataset"]].append(
                (r["model"], r["search_strategy"], r["seed"],
                 events[-1]["history"]))
    if not by_dataset:
        print("curves: no training.history events found (only runs made "
              "after the winner-history change have them) — skipped")
        return

    for dataset, entries in by_dataset.items():
        # ── val-loss curves ────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(7, 5))
        for model, strategy, seed, hist in sorted(
                entries, key=lambda e: (e[0], e[1], e[2])):
            epochs = [h["epoch"] for h in hist]
            vloss  = [h["val_loss"] for h in hist]
            ax.plot(epochs, vloss, color=STRATEGY_COLOR[strategy],
                    alpha=0.75, linewidth=1.6,
                    label=f"{model} {strategy} s{seed}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation loss")
        ax.set_title(f"{dataset.upper()} — winner training curves")
        ax.legend(fontsize=8, ncols=3)
        _save(fig, dataset, "curves_loss.png")

        # ── LR staircases ──────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(7, 5))
        for model, strategy, seed, hist in sorted(
                entries, key=lambda e: (e[0], e[1], e[2])):
            epochs = [h["epoch"] for h in hist]
            lrs    = [h["lr"] for h in hist]
            ax.step(epochs, lrs, where="post",
                    color=STRATEGY_COLOR[strategy], alpha=0.75,
                    linewidth=1.6, label=f"{model} {strategy} s{seed}")
        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Learning rate (log)")
        ax.set_title(f"{dataset.upper()} — LR decay protocol "
                     f"(halve on plateau, stop < {config.LR_MIN:g})")
        ax.legend(fontsize=8, ncols=3)
        _save(fig, dataset, "lr_decay.png")


# ── latency ────────────────────────────────────────────────────────────────────
def plot_latency():
    """Latency distribution per inference session from raw_latencies_ms."""
    infs = db.query_inference_runs(status="completed")
    if not infs:
        print("latency: no completed inference runs — skipped")
        return

    groups = defaultdict(list)
    for inf in infs:
        tr = db.get_training_run(str(inf["training_run_id"]))
        if tr and inf["raw_latencies_ms"] and tr["ablation"] is None:
            label = f"{tr['search_strategy'][:4]}-s{tr['seed']}"
            groups[tr["dataset"]].append((label, inf["raw_latencies_ms"]))

    for dataset, entries in groups.items():
        entries.sort(key=lambda e: e[0])
        labels = [e[0] for e in entries]
        data   = [e[1] for e in entries]

        fig, ax = plt.subplots(figsize=(max(6, len(entries) * 0.9), 5))
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True,
                        medianprops=dict(color="black"))
        for patch, (label, _) in zip(bp["boxes"], entries):
            strat = {"grid": "grid", "rand": "random",
                     "baye": "bayesian"}[label[:4]]
            patch.set_facecolor(STRATEGY_COLOR[strat])
            patch.set_alpha(0.7)
        ax.set_ylabel("Forward-pass latency (ms)")
        ax.set_title(f"{dataset.upper()} — inference latency "
                     f"({config.INFERENCE_RUNS} passes per session)")
        plt.xticks(rotation=45, ha="right")
        _save(fig, dataset, "latency.png")


# ── ablation displacement (Pareto arrows clean -> ablated) ────────────────────
def plot_ablation():
    """Arrows in (energy, accuracy) space from the clean baseline to each
    Tier-1 ablation (seed-averaged)."""
    rows = db.query_training_runs(status="completed")
    abl  = [r for r in rows
            if r["ablation"] is not None and r["search_strategy"] == "reuse"]
    if not abl:
        print("ablation: no Tier-1 (reuse) runs — skipped")
        return

    by_cell = defaultdict(list)
    for r in abl:
        by_cell[(r["dataset"], r["model"])].append(r)

    for (dataset, model), rs in by_cell.items():
        hp = rs[0]["hyperparams"]
        base = [r for r in rows if r["ablation"] is None
                and r["dataset"] == dataset and r["model"] == model
                and r["hyperparams"] == hp] or                [r for r in rows if r["ablation"] is None
                and r["dataset"] == dataset and r["model"] == model]
        if not base:
            continue
        bx = np.mean([r["energy_wh"] for r in base])
        by = np.mean([r["accuracy"] for r in base])

        specs = defaultdict(list)
        for r in rs:
            specs[f"{r['ablation']['type']}:{r['ablation']['arg']}"].append(r)

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter([bx], [by], s=160, color="black", zorder=5,
                   label="clean baseline")
        cmap = plt.cm.tab10
        for i, (spec, srs) in enumerate(sorted(specs.items())):
            xs = [r["energy_wh"] for r in srs]
            ys = [r["accuracy"] for r in srs]
            x, y = np.mean(xs), np.mean(ys)
            ax.annotate("", xy=(x, y), xytext=(bx, by),
                        arrowprops=dict(arrowstyle="->", lw=1.6,
                                        color=cmap(i % 10), alpha=0.85))
            ax.errorbar([x], [y],
                        xerr=[np.std(xs)] if len(xs) > 1 else None,
                        yerr=[np.std(ys)] if len(ys) > 1 else None,
                        fmt="o", ms=8, color=cmap(i % 10), label=spec,
                        capsize=3, zorder=5)
        ax.set_xlabel("Training energy (Wh)")
        ax.set_ylabel("Test accuracy")
        ax.set_title(f"{dataset.upper()} / {model.upper()} — "
                     f"ablation displacement (Tier 1)")
        ax.legend(fontsize=8, loc="best")
        _save(fig, dataset, f"ablation_{model}.png")


# ── cross-cutting: model x dataset heatmaps ────────────────────────────────────
def plot_matrix():
    """Model x dataset heatmaps: mean accuracy and mean training energy
    (clean runs, mean over seeds+strategies). Saved to plots/overview/."""
    rows = _completed_runs()
    if not rows:
        print("matrix: no data — skipped"); return
    models   = sorted({r["model"] for r in rows})
    datasets = sorted({r["dataset"] for r in rows})

    for metric, label, fname, fmt in [
        ("accuracy",  "mean test accuracy",       "matrix_accuracy.png", "{:.3f}"),
        ("energy_wh", "mean training energy (Wh)", "matrix_energy.png",  "{:.3f}"),
    ]:
        grid = np.full((len(models), len(datasets)), np.nan)
        for i, m in enumerate(models):
            for j, d in enumerate(datasets):
                vals = [r[metric] for r in rows
                        if r["model"] == m and r["dataset"] == d
                        and r[metric] is not None]
                if vals:
                    grid[i, j] = np.mean(vals)
        fig, ax = plt.subplots(
            figsize=(1.6 + 1.5 * len(datasets), 1.2 + 0.7 * len(models)))
        im = ax.imshow(grid, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(datasets)), datasets)
        ax.set_yticks(range(len(models)), models)
        for i in range(len(models)):
            for j in range(len(datasets)):
                if not np.isnan(grid[i, j]):
                    ax.text(j, i, fmt.format(grid[i, j]), ha="center",
                            va="center", fontsize=9,
                            color="white" if grid[i, j] < np.nanmean(grid)
                            else "black")
        fig.colorbar(im, ax=ax, label=label)
        ax.set_title(f"Model x dataset — {label}")
        ax.grid(False)
        _save(fig, "overview", fname)


# ── cross-cutting: multi-model pareto per dataset ──────────────────────────────
def plot_pareto_models():
    """All models on one accuracy-vs-energy scatter per dataset:
    color = model, marker = strategy."""
    rows = _completed_runs()
    by_ds = defaultdict(list)
    for r in rows:
        if r["accuracy"] is not None and r["energy_wh"] is not None:
            by_ds[r["dataset"]].append(r)
    for dataset, rs in by_ds.items():
        mc = _model_colors({r["model"] for r in rs})
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        for r in rs:
            ax.scatter(r["energy_wh"], r["accuracy"],
                       color=mc[r["model"]],
                       marker=STRATEGY_MARKER.get(r["search_strategy"], "o"),
                       s=90, alpha=0.85, edgecolors="black", linewidths=0.6)
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], marker="o", ls="", color=col, label=m)
                   for m, col in mc.items()]
        handles += [Line2D([], [], marker=mk, ls="", color="gray", label=s)
                    for s, mk in STRATEGY_MARKER.items()
                    if any(r["search_strategy"] == s for r in rs)]
        ax.legend(handles=handles, fontsize=8)
        ax.set_xlabel("Training energy of winning model (Wh)")
        ax.set_ylabel("Test accuracy")
        ax.set_title(f"{dataset.upper()} — all models, accuracy vs energy")
        _save(fig, dataset, "pareto_models.png")


# ── cross-cutting: vram per model ──────────────────────────────────────────────
def plot_vram():
    """Peak VRAM per model, dot per dataset (mean over runs)."""
    rows = [r for r in _completed_runs() if r["peak_vram_mb"] is not None]
    if not rows:
        print("vram: no data — skipped"); return
    models = sorted({r["model"] for r in rows})
    fig, ax = plt.subplots(figsize=(2 + 1.2 * len(models), 5))
    for j, d in enumerate(sorted({r["dataset"] for r in rows})):
        xs, ys = [], []
        for i, m in enumerate(models):
            vals = [r["peak_vram_mb"] for r in rows
                    if r["model"] == m and r["dataset"] == d]
            if vals:
                xs.append(i); ys.append(np.mean(vals))
        ax.plot(xs, ys, "o--", color=DATASET_COLOR.get(d, "gray"),
                label=d, ms=9, alpha=0.85)
    ax.set_xticks(range(len(models)), models)
    ax.set_ylabel("Peak VRAM (MB)")
    ax.set_title("Peak training VRAM per model")
    ax.legend(fontsize=8)
    _save(fig, "overview", "vram.png")


# ── main ───────────────────────────────────────────────────────────────────────
FIGURES = {
    "metagraph":  plot_metagraph,
    "pareto":     plot_pareto,
    "trajectory": plot_trajectory,
    "heatmap":    plot_heatmap,
    "curves":     plot_curves,
    "latency":    plot_latency,
    "ablation":   plot_ablation,
    "matrix":     plot_matrix,
    "pareto_models": plot_pareto_models,
    "vram":       plot_vram,
}

if __name__ == "__main__":
    args = sys.argv[1:]
    to_run = args if args else list(FIGURES.keys())
    for fig_name in to_run:
        if fig_name not in FIGURES:
            print(f"Unknown figure '{fig_name}'. Choose from {list(FIGURES)}")
            sys.exit(2)
        print(f"\n── {fig_name} " + "─" * 50)
        FIGURES[fig_name]()
    print(f"\nAll figures in {PLOT_ROOT}/")