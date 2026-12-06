#!/bin/bash
# slurm/campaign.slurm — one array task = one experiment cell.
#
# Submitted by slurm/submit_campaign.sh with the cells file as argument:
#     sbatch --array=1-243%8 slurm/campaign.slurm slurm/cells_main.txt
# Task N runs line N of the cells file through `python main.py run`.
#
# Safe to resubmit: a cell that already has a completed training run AND a
# completed inference is skipped; a cell whose training completed but whose
# inference is missing only reruns the inference. So rerunning failed tasks
# (or the whole array) never creates duplicate results:
#     sbatch --array=5,17,40 slurm/campaign.slurm slurm/cells_main.txt
#
#SBATCH --job-name=thesis
#SBATCH --partition=zen2_0256_a40x2
#SBATCH --qos=zen2_0256_a40x2
#SBATCH --gres=gpu:1
# no --mem / --cpus-per-task: on the A40 partition one GPU = half a node
# (8 cores + half the RAM); VSC rejects explicit memory settings there
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x_%A_%a.out

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
module load apptainer 2>/dev/null || true
set -a; source .env; set +a

CELLS=${1:?usage: sbatch --array=... slurm/campaign.slurm <cells file>}
ARGS=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$CELLS")
[ -n "$ARGS" ] || { echo "no line ${SLURM_ARRAY_TASK_ID} in $CELLS"; exit 2; }

# the repo and DATA_ROOT live on /gpfs, which Apptainer does not mount by
# default: without this the container sees neither the code nor the data
export APPTAINER_BINDPATH="$SLURM_SUBMIT_DIR,$DATA_ROOT"
RUN="apptainer exec --nv thesis.sif"
echo "== cell ${SLURM_ARRAY_TASK_ID} of $CELLS: $ARGS =="
echo "   node $(hostname), job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"

# what is already done for this cell? -> "done" | "inference <run_id>" | "train"
STATE=$($RUN python - $ARGS << 'PY'
import argparse, sys
import db
from experiments.ablations import parse_spec

p = argparse.ArgumentParser()
for f in ("--model", "--dataset", "--strategy", "--ablation"):
    p.add_argument(f, default=None)
p.add_argument("--seed", type=int)
p.add_argument("--device", default="auto")
a = p.parse_args(sys.argv[1:])
want = parse_spec(a.ablation) if a.ablation else None
want_cpu = a.device == "cpu"

rows = [r for r in db.query_training_runs(model=a.model, dataset=a.dataset,
                                          search_strategy=a.strategy, seed=a.seed,
                                          status="completed")
        if r["ablation"] == want and (r.get("device") == "cpu") == want_cpu]
for r in rows:
    if db.query_inference_runs(training_run_id=str(r["run_id"]), status="completed"):
        print("done"); break
else:
    print(f"inference {rows[0]['run_id']}" if rows else "train")
PY
)
echo "   state: $STATE"

case "$STATE" in
    done)
        echo "   already complete — skipping"; exit 0 ;;
    inference*)
        # --device auto: inference on the device the model was trained on
        $RUN python main.py inference --run-id "${STATE#inference }" ;;
    train)
        $RUN python main.py run $ARGS ;;
    *)
        echo "   could not determine cell state"; exit 1 ;;
esac
