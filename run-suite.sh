#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ "$#" -lt 2 ]; then
    echo "Usage: bash run-suite.sh LABEL DATASET [DATASET ...]" >&2
    exit 2
fi
label=$1
shift
if [[ ! "$label" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo 'Use only letters, digits, underscores, and hyphens in the suite label.' >&2
    exit 2
fi

mkdir -p logs runs
exec 9>"logs/suite-$label.lock"
flock -n 9 || exit 1
status=0
for seed in ${CRAFT_SEEDS:-0 1 2}; do
    for dataset in "$@"; do
        run="$dataset-seed$seed"
        run_dir="runs/$run"
        if [ -s "$run_dir/metrics.json" ]; then
            printf '[%s] Completed %s\n' "$(date -Is)" "$run"
            continue
        fi
        if [ -e "$run_dir" ]; then
            run_dir="runs/$run-retry-$(date +%Y%m%dT%H%M%S)"
        fi
        log="logs/${run_dir##*/}.log"
        printf '[%s] Starting %s (GPU %s), log %s\n' "$(date -Is)" "$run" "${CUDA_VISIBLE_DEVICES:-2}" "$log"
        if ! bash run-python.sh reproduce.py --dataset "$dataset" --data-root data --output "$run_dir" \
            --seed "$seed" --epochs "${CRAFT_EPOCHS:-200}" --patience "${CRAFT_PATIENCE:-15}" \
            --eval-batch-size "${CRAFT_EVAL_BATCH:-128}" > "$log" 2>&1; then
            printf '[%s] Failed %s, see %s\n' "$(date -Is)" "$run" "$log" >&2
            status=1
        else
            printf '[%s] Finished %s\n' "$(date -Is)" "$run"
        fi
        flock logs/summary.lock env/bin/python summarize.py
    done
done
exit "$status"
