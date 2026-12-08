#!/bin/bash
# slurm/smoke.slurm — GPU smoke test, submitted by setup_vsc.sh.
#
# Runs every code path the campaign uses once, with tiny budgets
# (THESIS_SMOKE=1), through the real CLI on an A40, then checks the result
# files and logs. Writes to $DATA_ROOT/smoke so nothing mixes with the real
# experiment results. Not a source of thesis results.
#
# Cells (all DBLP, seed 42):
#   gcn random, rgcn random, hgt random, simplehgn random, transe random
#                                    -> every model family incl. custom Simple-HGN
#   gcn bayesian                     -> Optuna path
#   gcn reuse --ablation sparsify:0.5 -> Tier-1 path (clean-winner lookup via
#                                       the files backend, ablation re-applied
#                                       at inference)
#   gcn reuse --device cpu           -> CPU comparison path (GPU not used,
#                                       CPU energy via RAPL)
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

# the repo and DATA_ROOT live on /gpfs, which Apptainer does not mount by
# default: without this the container sees neither the code nor the data
# DATA_ROOT is .../thesis/smoke here; smoke/data links to .../thesis/data,
# so mount the parent (.../thesis) to keep the link valid in the container
export APPTAINER_BINDPATH="$SLURM_SUBMIT_DIR,${DATA_ROOT%/smoke}"
RUN="apptainer exec --nv thesis.sif"

echo "== GPU =="
$RUN python -c "import torch; print('cuda:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
$RUN nvidia-smi --query-gpu=name,uuid,power.draw --format=csv,noheader

FAILED=()
cell() {   # cell <label> <main.py run args...>
    local label=$1; shift
    echo; echo "== $label =="
    if ! $RUN python main.py run "$@"; then
        FAILED+=("$label")
        echo "  -> command failed"
    fi
}

for MODEL in gcn rgcn hgt simplehgn transe; do
    cell "$MODEL random" --model $MODEL --dataset dblp --strategy random --seed 42
done
cell "gcn bayesian" --model gcn --dataset dblp --strategy bayesian --seed 42
# after the clean gcn runs: reuse borrows their best config
cell "gcn reuse sparsify:0.5" --model gcn --dataset dblp --strategy reuse \
     --seed 42 --ablation sparsify:0.5
cell "gcn reuse cpu" --model gcn --dataset dblp --strategy reuse \
     --seed 42 --device cpu

echo; echo "== CHECK =="
$RUN python - << 'PY'
import json, sys
from pathlib import Path
import config
import db

SPARSIFY = {"type": "sparsify", "arg": "0.5"}
CELLS = [  # (label, model, strategy, ablation, device)
    ("gcn random",             "gcn",       "random",   None,     "cuda"),
    ("rgcn random",            "rgcn",      "random",   None,     "cuda"),
    ("hgt random",             "hgt",       "random",   None,     "cuda"),
    ("simplehgn random",       "simplehgn", "random",   None,     "cuda"),
    ("transe random",          "transe",    "random",   None,     "cuda"),
    ("gcn bayesian",           "gcn",       "bayesian", None,     "cuda"),
    ("gcn reuse sparsify:0.5", "gcn",       "reuse",    SPARSIFY, "cuda"),
    ("gcn reuse cpu",          "gcn",       "reuse",    None,     "cpu"),
]


def gpu_selected_by(model, inference_id):
    """From the inference.completed log event (not a DB column)."""
    d = Path(config.LOG_DIR) / model / "dblp" / str(inference_id)
    for p in d.glob("*_inference_completed.json"):
        with open(p, encoding="utf-8") as f:
            return json.load(f).get("gpu_selected_by")   # payload is flat
    return None


def check(label, model, strategy, ablation, device):
    rows = [r for r in db.query_training_runs(model=model, dataset="dblp",
                                              search_strategy=strategy,
                                              status="completed")
            if r["ablation"] == ablation and r.get("device") == device]
    if not rows:
        return ["no completed training run"], None
    t, p = rows[0], []
    gpu = device == "cuda"

    # training
    if gpu:
        if not (t["energy_wh"] or 0) > 0:      p.append("training energy is 0")
        if t.get("energy_method") != "counter":p.append(f"training energy_method={t.get('energy_method')} (want counter)")
        if not (t["peak_vram_mb"] or 0) > 0:   p.append("VRAM not recorded")
    elif t.get("energy_method") != "not_used": p.append("CPU run measured the GPU")
    if t.get("cpu_energy_method") != "rapl":   p.append(f"cpu_energy_method={t.get('cpu_energy_method')} (want rapl)")
    if not (t.get("cpu_energy_wh") or 0) > 0:  p.append("CPU energy is 0")
    if not (t.get("peak_ram_mb") or 0) > 0:    p.append("RAM not recorded")
    if not (t.get("epochs_run") or 0) > 0:     p.append("epochs_run missing")

    # inference
    inf = db.query_inference_runs(training_run_id=str(t["run_id"]), status="completed")
    if not inf:
        p.append("no completed inference")
    else:
        i = inf[0]
        if i.get("device") != device:              p.append(f"inference ran on {i.get('device')} (want {device})")
        if i.get("cpu_energy_method") != "rapl":   p.append("inference CPU energy missing")
        if gpu:
            if not (i["energy_wh"] or 0) > 0:          p.append("inference energy is 0")
            if i.get("energy_method") != "counter":    p.append(f"inference energy_method={i.get('energy_method')} (want counter)")
            if not (i.get("energy_per_pass_wh") or 0) > 0: p.append("energy_per_pass_wh missing")
            sel = gpu_selected_by(model, i["inference_id"])
            if sel not in ("uuid", "only_gpu"):        p.append(f"GPU selected by {sel} (want uuid or only_gpu)")

    # path-specific
    if strategy == "reuse":
        clean = [r for r in db.query_training_runs(model=model, dataset="dblp",
                                                   status="completed")
                 if r["ablation"] is None and r.get("val_macro_f1") is not None
                 and r["search_strategy"] != "reuse" and r.get("device") != "cpu"]
        best = max(clean, key=lambda r: r["val_macro_f1"]) if clean else None
        if best is None or t["hyperparams"] != best["hyperparams"]:
            p.append("reuse did not borrow the best clean config")
        if t["search_n_trials"] != 1:
            p.append(f"reuse trained {t['search_n_trials']} configs (want 1)")
    return p, (t, inf[0] if inf else None)


all_ok = True
for label, model, strategy, ablation, device in CELLS:
    problems, rows = check(label, model, strategy, ablation, device)
    if problems:
        all_ok = False
        print(f"  FAIL {label:<24} " + "; ".join(problems))
    else:
        t, i = rows
        f = lambda v, fmt: "-" if v is None else format(v, fmt)
        print(f"  OK   {label:<24} acc={t['accuracy']:.3f}  "
              f"gpu={f(t['energy_wh'], '.4f')} Wh  cpu={f(t['cpu_energy_wh'], '.4f')} Wh  "
              f"vram={f(t['peak_vram_mb'], '.0f')} MB  ram={f(t['peak_ram_mb'], '.0f')} MB  "
              f"p50={i['latency_p50_ms']:.2f} ms")
sys.exit(0 if all_ok else 1)
PY
CHECK_RC=$?

echo
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "Commands that failed: ${FAILED[*]}"
fi
if [ $CHECK_RC -ne 0 ] || [ ${#FAILED[@]} -gt 0 ]; then
    echo "SMOKE FAILED"
    exit 1
fi
echo "SMOKE PASSED"