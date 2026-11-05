#!/bin/bash
# slurm/smoke.slurm — GPU smoke test, submitted by setup_vsc.sh.
#
# Runs one tiny cell per model family (homogeneous, relational, hetero, KGE)
# through the real CLI on an A40, then checks every result file. Writes to
# $DATA_ROOT/smoke so nothing mixes with the real experiment results.
#
#SBATCH --job-name=thesis-smoke
#SBATCH --partition=zen2_0256_a40x2
#SBATCH --qos=zen2_0256_a40x2
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/smoke_%j.out

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
module load apptainer 2>/dev/null || true

set -a; source .env; set +a
export DATA_ROOT="$DATA_ROOT/smoke"     # env beats .env inside python-dotenv
export THESIS_SMOKE=1                   # tiny budgets (see config.py)
rm -rf "$DATA_ROOT"/results "$DATA_ROOT"/logs "$DATA_ROOT"/checkpoints

RUN="apptainer exec --nv thesis.sif"

echo "== GPU =="
$RUN python -c "import torch; print('cuda:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
$RUN nvidia-smi --query-gpu=name,power.draw --format=csv,noheader

for MODEL in gcn rgcn hgt transe; do
    echo; echo "== $MODEL =="
    $RUN python main.py run --model $MODEL --dataset dblp --strategy random --seed 42
done

echo; echo "== CHECK =="
$RUN python - << 'PY'
import sys
import db

expected = ["gcn", "rgcn", "hgt", "transe"]
all_ok = True
for model in expected:
    rows = db.query_training_runs(model=model, status="completed")
    if not rows:
        print(f"  FAIL {model:<7} no completed training run"); all_ok = False; continue
    t = rows[0]
    inf = db.query_inference_runs(training_run_id=t["run_id"], status="completed")
    problems = []
    if not (t["energy_wh"] or 0) > 0:     problems.append("training energy is 0")
    if not (t["peak_vram_mb"] or 0) > 0:  problems.append("VRAM not recorded")
    if not inf:                           problems.append("no completed inference")
    elif not (inf[0]["energy_wh"] or 0) > 0: problems.append("inference energy is 0")
    if problems:
        print(f"  FAIL {model:<7} " + "; ".join(problems)); all_ok = False
    else:
        print(f"  OK   {model:<7} acc={t['accuracy']:.3f}  energy={t['energy_wh']:.4f} Wh  "
              f"vram={t['peak_vram_mb']:.0f} MB  inference p50={inf[0]['latency_p50_ms']:.2f} ms")
sys.exit(0 if all_ok else 1)
PY
