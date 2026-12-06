#!/bin/bash
# slurm/run_tier1.sh — submit (part of) the fixed-configuration ablations (Tier 1).
# Each cell reuses the best clean config of its dataset/model, so this refuses
# to submit until ALL main cells of every dataset/model in the batch are done.
#
#   bash slurm/run_tier1.sh --dataset dblp                         # 189 cells
#   bash slurm/run_tier1.sh --dataset dblp --model gcn             # 24 cells
#   bash slurm/run_tier1.sh --ablation sparsify:0.5                # 27 cells
#   bash slurm/run_tier1.sh --dataset acm --dry-run
#   bash slurm/run_tier1.sh --dataset imdb --force                 # skip the check
source "$(dirname "$0")/lib_batch.sh"
NEEDS_MAIN=1 batch_submit tier1 slurm/cells_tier1.txt 04:00:00 dataset model ablation seed -- "$@"