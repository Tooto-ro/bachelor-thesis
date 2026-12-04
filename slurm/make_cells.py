"""
slurm/make_cells.py
Writes the campaign's cell lists — one line per experiment cell, each line
being the arguments for `python main.py run`:

    slurm/cells_main.txt    clean benchmark: models x datasets x strategies x seeds
    slurm/cells_tier1.txt   fixed-config ablations (strategy reuse)
    slurm/cells_tier2.txt   re-tuned ablation (full search on the ablated graph)
    slurm/cells_cpu.txt     CPU comparison: best clean config retrained on CPU

Everything comes from config.py, so the lists are reproducible; commit the
generated files together with the config they came from.

Usage (from the repo root):
    python slurm/make_cells.py
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import config

OUT_DIR = Path(__file__).parent


def _line(model, dataset, strategy, seed, ablation=None, device=None):
    s = f"--model {model} --dataset {dataset} --strategy {strategy} --seed {seed}"
    s += f" --ablation {ablation}" if ablation else ""
    return s + (f" --device {device}" if device else "")


def main_cells() -> list[str]:
    return [_line(m, d, st, s)
            for d in config.DATASETS
            for m in config.MODELS
            for st in config.SEARCH_STRATEGIES
            for s in config.SEEDS]


def tier1_specs(model: str, dataset: str) -> list[str]:
    specs = [f"remove_edge_type:{p}" for p in config.ABLATION_EDGE_PAIRS[dataset]]
    specs += config.ABLATION_STRUCTURE_LEVELS
    if model not in config.KGE_MODELS:
        specs += config.ABLATION_FEATURE_LEVELS
    return specs


def tier1_cells() -> list[str]:
    return [_line(m, d, "reuse", s, spec)
            for d in config.DATASETS
            for m in config.MODELS
            for spec in tier1_specs(m, d)
            for s in config.SEEDS]


def tier2_cells() -> list[str]:
    return [_line(m, config.TIER2_DATASET, config.TIER2_STRATEGY, s,
                  config.TIER2_ABLATION)
            for m in config.MODELS
            for s in config.SEEDS]


def cpu_cells() -> list[str]:
    return [_line(m, d, "reuse", s, device="cpu")
            for d in config.DATASETS
            for m in config.MODELS
            for s in config.CPU_SEEDS]


def write_all(out_dir: Path = OUT_DIR) -> dict:
    files = {"cells_main.txt":  main_cells(),
             "cells_tier1.txt": tier1_cells(),
             "cells_tier2.txt": tier2_cells(),
             "cells_cpu.txt":   cpu_cells()}
    for name, lines in files.items():
        (out_dir / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {name: len(lines) for name, lines in files.items()}


if __name__ == "__main__":
    for name, n in write_all().items():
        print(f"  {name:<16} {n:>4} cells")