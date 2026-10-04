#!/bin/bash
# setup_vsc.sh — one-time preparation of VSC-5 for the thesis experiments.
#
# Run from the repo root on the LOGIN node (it has internet, compute nodes don't):
#     bash setup_vsc.sh             # normal setup
#     bash setup_vsc.sh --rebuild   # force a rebuild of thesis.sif
#
# Steps:
#   1. check .env
#   2. build thesis.sif (skipped if it exists, unless --rebuild)
#   3. create the folders under DATA_ROOT
#   4. download datasets + compute splits (inside the container)
#   5. submit the GPU smoke job and wait for it
#   6. report whether the cluster is ready

set -euo pipefail
cd "$(dirname "$0")"

ok()   { echo "  [OK]   $*"; }
fail() { echo "  [FAIL] $*"; exit 1; }
step() { echo; echo "== $* =="; }

# ── 1. .env ────────────────────────────────────────────────────────────────────
step "1/6  Checking .env"
[ -f .env ] || fail ".env missing — create it first (see thesis README / chat notes)"
set -a; source .env; set +a

need() {
    local key=$1 want=$2
    [ "${!key:-}" == "$want" ] || fail ".env: $key must be '$want' (is '${!key:-}')"
    ok "$key=$want"
}
need ENV_LABEL   vsc5
need DB_BACKEND  files
need LOG_BACKEND local
[ -n "${DATA_ROOT:-}" ]    || fail ".env: DATA_ROOT is not set"
[[ "$DATA_ROOT" == /* ]]   || fail ".env: DATA_ROOT must be an absolute path"
ok "DATA_ROOT=$DATA_ROOT"

# ── 2. container ───────────────────────────────────────────────────────────────
step "2/6  Container"
module load apptainer 2>/dev/null || true         # no-op if already on PATH
command -v apptainer >/dev/null || fail "apptainer not found (try: module avail apptainer)"

# keep the (large) build cache off the small $HOME quota
export APPTAINER_CACHEDIR="$DATA_ROOT/.apptainer/cache"
export APPTAINER_TMPDIR="$DATA_ROOT/.apptainer/tmp"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

if [ ! -f thesis.sif ] || [ "${1:-}" == "--rebuild" ]; then
    echo "  building thesis.sif (several minutes) ..."
    apptainer build --force --fakeroot thesis.sif thesis.def \
        || fail "build failed — if --fakeroot is not allowed, build with Docker on the laptop and 'apptainer pull' instead"
    ok "thesis.sif built"
else
    ok "thesis.sif exists (use --rebuild to rebuild)"
fi

# ── 3. folders ─────────────────────────────────────────────────────────────────
step "3/6  Folders under DATA_ROOT"
mkdir -p "$DATA_ROOT"/data/raw "$DATA_ROOT"/data/cache \
         "$DATA_ROOT"/results/training "$DATA_ROOT"/results/inference \
         "$DATA_ROOT"/logs "$DATA_ROOT"/checkpoints \
         "$DATA_ROOT"/smoke slurm_logs
# the smoke run gets its own results/logs/checkpoints but shares the datasets
ln -sfn "$DATA_ROOT/data" "$DATA_ROOT/smoke/data"
ok "folders ready"

# ── 4. datasets ────────────────────────────────────────────────────────────────
step "4/6  Datasets (download + splits)"
apptainer exec thesis.sif python -c "
import config
from datasets.loader import load
for name in config.DATASETS:
    load(name)
print('datasets:', ', '.join(config.DATASETS))
" || fail "dataset download failed"
ok "datasets cached in $DATA_ROOT/data"

# ── 5. GPU smoke job ───────────────────────────────────────────────────────────
step "5/6  GPU smoke job (waiting for it to run and finish)"
if sbatch --wait slurm/smoke.slurm; then
    SMOKE_OK=1
else
    SMOKE_OK=0
fi
LOG=$(ls -t slurm_logs/smoke_*.out 2>/dev/null | head -1 || true)

# ── 6. report ──────────────────────────────────────────────────────────────────
step "6/6  Result"
[ -n "$LOG" ] && tail -n 20 "$LOG"
echo
if [ "$SMOKE_OK" == "1" ]; then
    echo "  Cluster is READY. Submit the experiment jobs with sbatch."
else
    echo "  Smoke job FAILED — see ${LOG:-slurm_logs/}. Do not start the campaign yet."
    exit 1
fi
