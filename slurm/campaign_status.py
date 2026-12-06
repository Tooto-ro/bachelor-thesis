"""
slurm/campaign_status.py — where the campaign stands, from the result files.

    python slurm/campaign_status.py                     # table per part × dataset
    python slurm/campaign_status.py --check-main BATCH  # exit 1 unless every
                                                        # (dataset, model) in BATCH
                                                        # has all its main cells done

A cell is "done" when its training run completed AND its inference completed
(the same rule campaign.slurm uses to skip cells). Used by status.sh and by
run_tier1.sh / run_cpu.sh (which borrow the best clean config, so they must
wait until all clean runs of that dataset/model exist).
"""

import argparse
import shlex
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
sys.path.append(str(Path(__file__).parent))

import config
import db
from make_cells import main_cells, tier1_cells, tier2_cells, cpu_cells

PARTS = {"main": main_cells, "tier1": tier1_cells, "tier2": tier2_cells,
         "cpu": cpu_cells}


def parse_line(line: str) -> dict:
    toks = shlex.split(line)
    a = {toks[i][2:]: toks[i + 1] for i in range(0, len(toks) - 1, 2)}
    a["seed"] = int(a["seed"])
    if a.get("ablation"):
        kind, arg = a["ablation"].split(":", 1)          # same shape as parse_spec
        a["ablation"] = {"type": kind, "arg": arg}
    else:
        a["ablation"] = None
    a["cpu"] = a.get("device") == "cpu"
    return a


def _key(model, dataset, strategy, seed, ablation, cpu):
    abl = None if ablation is None else (ablation["type"], str(ablation["arg"]))
    return (model, dataset, strategy, int(seed), abl, bool(cpu))


def load_state():
    """{cell key: 'done' | 'trained' | 'failed'} from all result files."""
    done_inf = {str(i["training_run_id"])
                for i in db.query_inference_runs(status="completed")}
    state = {}
    for r in db.query_training_runs():
        k = _key(r["model"], r["dataset"], r["search_strategy"], r["seed"],
                 r["ablation"], r.get("device") == "cpu")
        if r["status"] == "completed":
            s = "done" if str(r["run_id"]) in done_inf else "trained"
        elif r["status"] == "failed":
            s = "failed"
        else:
            s = "running"
        # best state wins: done > trained > running > failed
        rank = {"done": 3, "trained": 2, "running": 1, "failed": 0}
        if k not in state or rank[s] > rank[state[k]]:
            state[k] = s
    return state


def cell_state(cell: dict, state: dict) -> str:
    k = _key(cell["model"], cell["dataset"], cell["strategy"], cell["seed"],
             cell["ablation"], cell["cpu"])
    return state.get(k, "todo")


def table(state):
    cols = ["done", "trained", "running", "failed", "todo"]
    print(f"{'part':<7}{'dataset':<9}" + "".join(f"{c:>9}" for c in cols) + f"{'total':>9}")
    for part, cells in PARTS.items():
        per_ds = defaultdict(Counter)
        for line in cells():
            c = parse_line(line)
            per_ds[c["dataset"]][cell_state(c, state)] += 1
        for ds in config.DATASETS:
            if ds not in per_ds:
                continue
            cnt = per_ds[ds]
            print(f"{part:<7}{ds:<9}" + "".join(f"{cnt[c]:>9}" for c in cols)
                  + f"{sum(cnt.values()):>9}")
    print("\ndone = trained + inference · trained = inference missing "
          "(rerun the cell: only inference is redone)")


def check_main(batch_file: str, state) -> int:
    pairs = sorted({(c["dataset"], c["model"]) for c in
                    (parse_line(l) for l in Path(batch_file).read_text().splitlines() if l.strip())})
    main = [parse_line(l) for l in main_cells()]
    missing = []
    for ds, m in pairs:
        cells = [c for c in main if c["dataset"] == ds and c["model"] == m]
        n_done = sum(cell_state(c, state) == "done" for c in cells)
        if n_done < len(cells):
            missing.append(f"{ds}/{m}: {n_done}/{len(cells)} main cells done")
    if missing:
        print("main runs not complete for:")
        for x in missing:
            print("   ", x)
        return 1
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check-main", metavar="BATCH_FILE")
    a = p.parse_args()
    st = load_state()
    sys.exit(check_main(a.check_main, st) if a.check_main else table(st) or 0)