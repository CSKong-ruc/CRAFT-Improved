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

# Check the same effective options as reproduce.py, including dataset-specific defaults.
check_run() {
    env/bin/python - "$@" <<'PY'
import json
from pathlib import Path
from reproduce import parse_args, EVAL_NEGATIVES

args = parse_args()
folder = args.output
for name in ("best.pkl", "metrics.json"):
    path = folder / name
    if not path.is_file() or not path.stat().st_size:
        raise SystemExit(f"Missing or empty {path}")
try:
    record = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
except (OSError, ValueError) as error:
    raise SystemExit(f"Invalid metrics in {folder}: {error}")
if not isinstance(record, dict) or not isinstance(record.get("config"), dict):
    raise SystemExit(f"Missing configuration in {folder}/metrics.json")
if record.get("smoke_test") is not False or record.get("candidate_count") != EVAL_NEGATIVES + 1:
    raise SystemExit(f"Not a full 101-candidate evaluation: {folder}")
for key, expected in vars(args).items():
    # A copied checkpoint can have a different output path and logging interval.
    if key in ("output", "log_every", "resume_every"):
        continue
    if isinstance(expected, Path):
        expected = str(expected)
    if record["config"].get(key) != expected:
        raise SystemExit(f"Incompatible {key} in {folder}/metrics.json (expected {expected!r})")
score = record.get("test_mrr")
if not isinstance(score, (float, int)) or not 0 < score <= 1:
    raise SystemExit(f"Missing or invalid test MRR in {folder}/metrics.json")
PY
}

mkdir -p logs runs
exec 9>>"logs/suite-$label.lock"
flock -n 9 || exit 1
status=0
for seed in ${CRAFT_SEEDS:-0 1 2}; do
    for dataset in "$@"; do
        if [[ ! "$dataset" =~ ^[a-zA-Z0-9_-]+$ || ! "$seed" =~ ^(0|[1-9][0-9]*)$ ]]; then
            echo "Invalid dataset or seed: $dataset $seed" >&2
            exit 2
        fi
        run="$dataset-seed$seed"
        run_dir="runs/$run"
        args=(--dataset "$dataset" --data-root data --output "$run_dir" --seed "$seed"
              --epochs "${CRAFT_EPOCHS:-200}" --patience "${CRAFT_PATIENCE:-15}"
              --eval-batch-size "${CRAFT_EVAL_BATCH:-128}")
        # Separate suite labels can still target the same dataset and seed.
        exec 8>>"logs/$run.lock"
        flock -n 8 || { echo "Run already active: $run" >&2; exit 1; }
        if [[ -e "$run_dir" || -L "$run_dir" ]]; then
            if ! check_run "${args[@]}"; then
                echo "Refusing to overwrite $run_dir. Back up the entire directory outside runs/ and move it aside manually before retrying." >&2
                exit 1
            fi
            printf '[%s] Completed %s\n' "$(date -Is)" "$run"
            continue
        fi
        log="logs/$run.log"
        if [[ -e "$log" || -L "$log" ]]; then
            log=$(mktemp "logs/$run.XXXXXXXX.log")
        fi
        printf '[%s] Starting %s (GPU %s), log %s\n' "$(date -Is)" "$run" "${CUDA_VISIBLE_DEVICES:-2}" "$log"
        if ! bash run-python.sh reproduce.py "${args[@]}" > "$log" 2>&1 || ! check_run "${args[@]}"; then
            printf '[%s] Failed %s, see %s\n' "$(date -Is)" "$run" "$log" >&2
            status=1
            continue
        else
            printf '[%s] Finished %s\n' "$(date -Is)" "$run"
        fi
        flock logs/summary.lock env/bin/python summarize.py
    done
done
exit "$status"
