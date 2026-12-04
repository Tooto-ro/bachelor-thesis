#!/bin/bash
# slurm/run_smoke.sh — submit the GPU smoke test, wait, print the report.
# Run from the repo root on the login node, after setup_vsc.sh is done:
#     bash slurm/run_smoke.sh

set -euo pipefail
cd "$(dirname "$0")/.."

[ -f thesis.sif ] || { echo "thesis.sif missing — run setup_vsc.sh first"; exit 1; }
mkdir -p slurm_logs

JOB_ID=$(sbatch --parsable slurm/smoke.slurm) \
    || { echo "sbatch rejected the smoke job (check partition/qos in slurm/smoke.slurm)"; exit 1; }
JOB_ID=${JOB_ID%%;*}
LOG="slurm_logs/smoke_${JOB_ID}.out"
echo "Smoke job $JOB_ID submitted (log: $LOG). Waiting (Ctrl+C stops waiting, not the job) ..."

while squeue -h -j "$JOB_ID" 2>/dev/null | grep -q .; do
    sleep 30
done
STATE=$(sacct -j "$JOB_ID" -X -n -o State 2>/dev/null | head -1 | tr -d ' ')

echo
[ -f "$LOG" ] && sed -n '/== CHECK ==/,$p' "$LOG"
echo
if [ "$STATE" == "COMPLETED" ]; then
    echo "Smoke job $JOB_ID passed — the cluster is ready for: bash slurm/submit_campaign.sh"
else
    echo "Smoke job $JOB_ID ended with state '${STATE:-unknown}' — full log: $LOG"
    exit 1
fi