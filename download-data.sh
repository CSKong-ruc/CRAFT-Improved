#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
endpoint="$CRAFT_HF_ENDPOINT"
pids=()
for dataset in GoogleLocal YouTube Flickr ML-20M; do
    mkdir -p "data/$dataset"
    for file in "$dataset.csv" "$dataset"_test_ns.npy; do
        if [ -s "data/$dataset/$file" ]; then continue; fi
        (
            curl --fail --location --silent --show-error --retry 3 --connect-timeout 12 --max-time 1200 "$endpoint/datasets/TGB-Seq/$dataset/resolve/main/$file" -o "data/$dataset/$file.mirror.part"
            mv "data/$dataset/$file.mirror.part" "data/$dataset/$file"
            ls -lh "data/$dataset/$file"
        ) &
        pids+=("$!")
    done
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
