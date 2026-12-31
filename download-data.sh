#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
endpoint="${CRAFT_HF_ENDPOINT:-https://huggingface.co}"
if (( $# == 0 )); then set -- GoogleLocal YouTube Flickr ML-20M; fi
pids=()
for dataset in "$@"; do
    case "$dataset" in
        GoogleLocal|YouTube|Flickr|ML-20M) ;;
        *) echo "Unknown dataset: $dataset" >&2; exit 2 ;;
    esac
    mkdir -p "data/$dataset"
    for file in "$dataset.csv" "$dataset"_test_ns.npy; do
        if [ -s "data/$dataset/$file" ]; then continue; fi
        if [[ -e "data/$dataset/$file" ]]; then
            echo "Empty file: data/$dataset/$file. Move it aside before retrying." >&2
            exit 1
        fi
        (
            target="data/$dataset/$file"
            part=$(mktemp "$target.XXXXXXXX.part")
            trap 'rm -f -- "$part"' EXIT
            curl --fail --location --silent --show-error --retry 3 --connect-timeout 12 --max-time 1200 \
                "$endpoint/datasets/TGB-Seq/$dataset/resolve/main/$file" -o "$part"
            expected=$(awk -v f="$target" '$2 == f {print $1}' data.sha256)
            printf '%s  %s\n' "$expected" "$part" | sha256sum -c -
            mv -n "$part" "$target"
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
