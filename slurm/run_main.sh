#!/bin/bash
# slurm/run_main.sh — submit (part of) the clean benchmark.
#
#   bash slurm/run_main.sh                                  # all 243 cells
#   bash slurm/run_main.sh --dataset dblp                   # 81 cells
#   bash slurm/run_main.sh --dataset dblp --model gat       # 9 cells
#   bash slurm/run_main.sh --model hgt --strategy grid      # 9 cells
#   bash slurm/run_main.sh --dataset acm --parallel 4       # at most 4 at once
#   bash slurm/run_main.sh --dataset imdb --dry-run         # show, don't submit
#
# Submits and exits. Finished cells are skipped, so re-running a batch only
# redoes what failed or never ran.
source "$(dirname "$0")/lib_batch.sh"
batch_submit main slurm/cells_main.txt 24:00:00 dataset model strategy seed -- "$@"