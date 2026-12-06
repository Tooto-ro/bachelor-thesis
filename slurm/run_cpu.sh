#!/bin/bash
# slurm/run_cpu.sh — submit (part of) the CPU comparison: each model's best
# clean GPU config retrained and run for inference on the CPU (8 cores of the
# A40 node; the GPU is allocated but unused). Refuses to submit until all main
# cells of every dataset/model in the batch are done.
#
#   bash slurm/run_cpu.sh --dataset dblp                # 27 cells
#   bash slurm/run_cpu.sh --dataset dblp --model gcn    # 3 cells
#   bash slurm/run_cpu.sh --dataset acm --dry-run
source "$(dirname "$0")/lib_batch.sh"
NEEDS_MAIN=1 batch_submit cpu slurm/cells_cpu.txt 24:00:00 dataset model seed -- "$@"