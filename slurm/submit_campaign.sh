#!/bin/bash
# slurm/submit_campaign.sh — submit the whole campaign as three job arrays.
#
#   main  : clean benchmark (cells_main.txt)
#   tier2 : re-tuned ablation (cells_tier2.txt) — independent, starts right away
#   tier1 : fixed-config ablations (cells_tier1.txt) — waits until every main
#           task has ENDED (afterany), because reuse borrows the clean winners
#   cpu   : CPU comparison (cells_cpu.txt) — same dependency as tier1. Runs on
#           the same A40 nodes (half node: 8 cores); the GPU is allocated
#           (policy) but not used
#
# Run from the repo root on the login node, after setup_vsc.sh passed:
#     bash slurm/submit_campaign.sh            # at most 8 GPUs at once per array
#     bash slurm/submit_campaign.sh 4          # at most 4
#
# Resubmit failed tasks of one array later (finished cells are skipped):
#     sbatch --array=5,17 slurm/campaign.slurm slurm/cells_main.txt
# List failed tasks of a job:
#     sacct -j <job_id> -X -n -o JobID%20,State | grep -v COMPLETED

set -euo pipefail
cd "$(dirname "$0")/.."

MAX_PARALLEL=${1:-8}
mkdir -p slurm_logs

apptainer exec thesis.sif python slurm/make_cells.py

n() { wc -l < "$1" | tr -d ' '; }
submit() {   # submit <cells file> <time limit> [extra sbatch args...]
    local cells=$1 time=$2; shift 2
    sbatch --parsable --array=1-$(n "$cells")%"$MAX_PARALLEL" --time="$time" \
           "$@" slurm/campaign.slurm "$cells"
}

MAIN=$(submit slurm/cells_main.txt 24:00:00 --job-name=thesis-main)
MAIN=${MAIN%%;*}
TIER2=$(submit slurm/cells_tier2.txt 08:00:00 --job-name=thesis-tier2)
TIER2=${TIER2%%;*}
TIER1=$(submit slurm/cells_tier1.txt 04:00:00 --job-name=thesis-tier1 \
               --dependency=afterany:"$MAIN")
TIER1=${TIER1%%;*}
CPU=$(submit slurm/cells_cpu.txt 24:00:00 --job-name=thesis-cpu \
             --dependency=afterany:"$MAIN")
CPU=${CPU%%;*}

echo
echo "  main  : job $MAIN   ($(n slurm/cells_main.txt) cells)"
echo "  tier2 : job $TIER2  ($(n slurm/cells_tier2.txt) cells)"
echo "  tier1 : job $TIER1  ($(n slurm/cells_tier1.txt) cells, starts after $MAIN)"
echo "  cpu   : job $CPU    ($(n slurm/cells_cpu.txt) cells, starts after $MAIN)"
echo
echo "  watch:  squeue -u \$USER"
echo "  logs :  slurm_logs/thesis-<array>_<job>_<task>.out"