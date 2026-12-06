#!/bin/bash
# slurm/lib_batch.sh — shared logic of run_main.sh / run_tier1.sh / run_tier2.sh /
# run_cpu.sh. Not run directly: the run_*.sh scripts `source` it.
#
# Filters lines of a cell list, writes them to a batch file and submits that
# file as ONE job array of slurm/campaign.slurm (one task = one cell).
# Finished cells are skipped by campaign.slurm, so overlapping batches never
# create duplicate results.
#
# Flags (each run_*.sh allows a subset):
#   --dataset D --model M --strategy S --seed N --ablation A   filters (exact match)
#   --parallel N   at most N cells of this batch on GPUs at once (default 8)
#   --dry-run      only show the matching cells, submit nothing
#   --force        (tier1 / cpu) submit even if the main runs are not complete

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# batch_submit <part> <cells file> <time limit> <allowed filter flags...> -- "$@"
# Set NEEDS_MAIN=1 before calling to refuse batches whose dataset/model pairs
# do not have all their main cells done yet (tier1 and cpu borrow those configs).
batch_submit() {
    local part=$1 cells=$2 time=$3; shift 3
    local allowed=()
    while [ "$1" != "--" ]; do allowed+=("$1"); shift; done
    shift

    local -A want=()
    local parallel=8 dry=0 force=0
    while [ $# -gt 0 ]; do
        case "$1" in
            --parallel) parallel=$2; shift 2 ;;
            --dry-run)  dry=1; shift ;;
            --force)    force=1; shift ;;
            --*)
                local key=${1#--}
                [[ " ${allowed[*]} " == *" $key "* ]] \
                    || { echo "$part: unknown or unsupported flag $1 (allowed: ${allowed[*]/#/--} --parallel --dry-run)"; exit 2; }
                [ $# -ge 2 ] || { echo "$part: $1 needs a value"; exit 2; }
                want[$key]=$2; shift 2 ;;
            *) echo "$part: unexpected argument '$1'"; exit 2 ;;
        esac
    done

    # (re)generate the cell lists from config.py, inside the container
    [ -f thesis.sif ] || { echo "thesis.sif missing — run setup_vsc.sh first"; exit 1; }
    module load apptainer 2>/dev/null || true
    set -a; source ./.env; set +a
    export APPTAINER_BINDPATH="$PWD,$DATA_ROOT"
    apptainer exec thesis.sif python slurm/make_cells.py >/dev/null

    # keep the lines whose --key value matches every given filter
    local filt=""
    for k in "${!want[@]}"; do filt+="$k=${want[$k]};"; done
    mkdir -p slurm/batches slurm_logs
    local stamp; stamp=$(date +%Y%m%d_%H%M%S)
    local batch="slurm/batches/${part}_${stamp}_$$.txt"
    awk -v filt="$filt" '
        BEGIN { n = split(filt, f, ";"); for (i = 1; i <= n; i++) if (f[i] != "") { split(f[i], kv, "="); w[kv[1]] = kv[2] } }
        { delete a; for (i = 1; i < NF; i++) if ($i ~ /^--/) a[substr($i, 3)] = $(i + 1)
          ok = 1; for (k in w) if (a[k] != w[k]) ok = 0
          if (ok) print }' "$cells" > "$batch"

    local n; n=$(wc -l < "$batch" | tr -d ' ')
    echo "$part: $n cell(s) match${filt:+ ($filt)}"
    if [ "$n" -eq 0 ]; then rm -f "$batch"; exit 1; fi
    head -n 5 "$batch" | sed 's/^/    /'
    [ "$n" -gt 5 ] && echo "    ... ($((n - 5)) more)"

    if [ "${NEEDS_MAIN:-0}" == "1" ] && [ "$force" -eq 0 ]; then
        if ! apptainer exec thesis.sif python slurm/campaign_status.py --check-main "$batch"; then
            rm -f "$batch"
            echo "not submitted — finish those main cells first (or add --force)"
            exit 1
        fi
        echo "main runs complete for every dataset/model in this batch"
    fi

    if [ "$dry" -eq 1 ]; then rm -f "$batch"; echo "dry run — nothing submitted"; return 0; fi

    local job
    job=$(sbatch --parsable --array=1-"$n"%"$parallel" --time="$time" \
                 --job-name="thesis-$part" slurm/campaign.slurm "$batch") \
        || { echo "sbatch rejected the batch"; exit 1; }
    job=${job%%;*}
    echo
    echo "submitted: job $job ($n cells, at most $parallel at once, $time per cell)"
    echo "batch    : $batch"
    echo "logs     : slurm_logs/thesis-${part}_${job}_<task>.out"
    echo "progress : bash slurm/status.sh"
}