#!/bin/bash
# slurm/status.sh — how the campaign is looking.
#   bash slurm/status.sh
# Per part and dataset: done / trained (inference missing) / running / failed /
# todo, from the result files; then your thesis jobs in the queue.
set -euo pipefail
cd "$(dirname "$0")/.."
module load apptainer 2>/dev/null || true
set -a; source ./.env; set +a
export APPTAINER_BINDPATH="$PWD,$DATA_ROOT"

apptainer exec thesis.sif python slurm/make_cells.py >/dev/null
apptainer exec thesis.sif python slurm/campaign_status.py

echo
echo "queue (your thesis jobs):"
squeue -u "$USER" -h -r -o "%j %T" | grep '^thesis' \
    | awk '{n[$1" "$2]++} END {if (!length(n)) print "    none"; for (k in n) printf "    %-20s %s\n", k, n[k]}' \
    | sort