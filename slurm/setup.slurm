#!/bin/bash
# slurm/setup.slurm — the heavy part of the one-time setup, on an A40 node.
# Submitted by setup_vsc.sh (don't sbatch it by hand unless you know why).
#
#   1. build thesis.sif from thesis.def   (skipped if it exists, unless REBUILD=1)
#   2. download the datasets + compute the splits (inside the container)
#   3. run the test suite inside the container, on the GPU
#
# Compute nodes have internet and allow --fakeroot builds (checked 2026-12-04).
#
#SBATCH --job-name=thesis-setup
#SBATCH --partition=zen2_0256_a40x2
#SBATCH --qos=zen2_0256_a40x2
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/setup_%j.out

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
module load apptainer 2>/dev/null || true
set -a; source .env; set +a
# the repo and DATA_ROOT live on /gpfs, which Apptainer does not mount by
# default: without this the container sees neither the code nor the data
export APPTAINER_BINDPATH="$SLURM_SUBMIT_DIR,$DATA_ROOT"

fail() { echo; echo "  [FAIL] $*"; echo "SETUP FAILED"; exit 1; }
step() { echo; echo "== $* =="; }

# ── 1. container ───────────────────────────────────────────────────────────────
step "1/3  Container"
# build cache on project storage (small $HOME quota), scratch on the node
export APPTAINER_CACHEDIR="$DATA_ROOT/.apptainer/cache"
export APPTAINER_TMPDIR="${TMPDIR:-/tmp}"
mkdir -p "$APPTAINER_CACHEDIR"

if [ ! -f thesis.sif ] || [ "${REBUILD:-0}" == "1" ]; then
    echo "  building thesis.sif (several minutes) ..."
    apptainer build --force --fakeroot thesis.sif thesis.def \
        || fail "container build failed (see above)"
    echo "  [OK] thesis.sif built"
else
    echo "  [OK] thesis.sif exists (setup_vsc.sh --rebuild to rebuild)"
fi

RUN="apptainer exec --nv thesis.sif"

# ── 2. datasets ────────────────────────────────────────────────────────────────
step "2/3  Datasets (download + splits)"
$RUN python -c "
import config
from datasets.loader import load
for name in config.DATASETS:
    load(name)
print('  datasets:', ', '.join(config.DATASETS))
" || fail "dataset download failed"
echo "  [OK] datasets cached in $DATA_ROOT/data"

# ── 3. tests ───────────────────────────────────────────────────────────────────
step "3/3  Tests (inside the container, on the GPU)"
$RUN nvidia-smi --query-gpu=name,uuid --format=csv,noheader
# Postgres tests skip themselves here (DB_BACKEND=files)
$RUN python -m pytest tests/ -q -rs -p no:cacheprovider \
    || fail "tests failed (see above)"

echo
echo "SETUP PASSED"