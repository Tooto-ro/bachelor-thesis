#!/bin/bash
# slurm/run_tier2.sh — submit (part of) the re-tuned ablation (Tier 2):
# all 9 models, DBLP, sparsify 0.5, Bayesian search, 3 seeds = 27 cells.
# Runs its own search, so it does not wait for the main runs.
#
#   bash slurm/run_tier2.sh                  # all 27
#   bash slurm/run_tier2.sh --model hgt      # 3 cells
#   bash slurm/run_tier2.sh --dry-run
source "$(dirname "$0")/lib_batch.sh"
batch_submit tier2 slurm/cells_tier2.txt 08:00:00 model seed -- "$@"