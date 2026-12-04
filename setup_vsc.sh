#!/bin/bash
# setup_vsc.sh — one-time preparation of VSC-5 for the thesis experiments.
#
# Run from the repo root on the login node; nothing heavy runs here:
#     bash setup_vsc.sh             # normal setup
#     bash setup_vsc.sh --rebuild   # force a rebuild of thesis.sif
#
# Steps:
#   1. check .env                                  (login node)
#   2. create the folders under DATA_ROOT          (login node)
#   3. submit slurm/setup.slurm and wait for it    (A40 node):
#        build thesis.sif, download datasets + splits, run the tests
#   4. report the result
#
# Afterwards, when you are ready: bash slurm/run_smoke.sh

set -euo pipefail
cd "$(dirname "$0")"

ok()   { echo "  [OK]   $*"; }
fail() { echo "  [FAIL] $*"; exit 1; }
step() { echo; echo "== $* =="; }

# ── 1. .env ────────────────────────────────────────────────────────────────────
step "1/4  Checking .env"
[ -f .env ] || fail ".env missing — create it first (see .env_example)"
set -a; source .env; set +a

need() {
    local key=$1 want=$2
    [ "${!key:-}" == "$want" ] || fail ".env: $key must be '$want' (is '${!key:-}')"
    ok "$key=$want"
}
need ENV_LABEL  vsc5
need DB_BACKEND files
[ -n "${DATA_ROOT:-}" ]  || fail ".env: DATA_ROOT is not set"
[[ "$DATA_ROOT" == /* ]] || fail ".env: DATA_ROOT must be an absolute path"
ok "DATA_ROOT=$DATA_ROOT"

# ── 2. folders ─────────────────────────────────────────────────────────────────
step "2/4  Folders under DATA_ROOT"
mkdir -p "$DATA_ROOT"/data/raw "$DATA_ROOT"/data/cache \
         "$DATA_ROOT"/results/training "$DATA_ROOT"/results/inference \
         "$DATA_ROOT"/logs "$DATA_ROOT"/checkpoints \
         "$DATA_ROOT"/smoke slurm_logs
# the smoke run gets its own results/logs/checkpoints but shares the datasets
ln -sfn "$DATA_ROOT/data" "$DATA_ROOT/smoke/data"
ok "folders ready"

# ── 3. setup job ───────────────────────────────────────────────────────────────
step "3/4  Setup job (container, datasets, tests) — waiting for it"
REBUILD=0
[ "${1:-}" == "--rebuild" ] && REBUILD=1
JOB_ID=$(sbatch --parsable --export=ALL,REBUILD=$REBUILD slurm/setup.slurm) \
    || fail "sbatch rejected the setup job (check partition/qos in slurm/setup.slurm)"
JOB_ID=${JOB_ID%%;*}                               # strip ';cluster' if present
LOG="slurm_logs/setup_${JOB_ID}.out"
ok "submitted as job $JOB_ID (log: $LOG)"
echo "  waiting (queue + build can take a while; Ctrl+C stops waiting, not the job) ..."

while squeue -h -j "$JOB_ID" 2>/dev/null | grep -q .; do
    sleep 30
done
STATE=$(sacct -j "$JOB_ID" -X -n -o State 2>/dev/null | head -1 | tr -d ' ')

# ── 4. report ──────────────────────────────────────────────────────────────────
step "4/4  Result"
[ -f "$LOG" ] && tail -n 30 "$LOG"
echo
if [ "$STATE" == "COMPLETED" ]; then
    echo "  Setup DONE (job $JOB_ID). Next: bash slurm/run_smoke.sh"
else
    echo "  Setup job $JOB_ID ended with state '${STATE:-unknown}' — see $LOG."
    exit 1
fi