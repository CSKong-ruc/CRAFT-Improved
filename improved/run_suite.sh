#!/usr/bin/env bash
# Run from any directory. The output must be new to avoid touching completed runs.
set -euo pipefail
cd "$(dirname "$0")/.."
root="${1:-improved/exp-$(date +%Y%m%d-%H%M%S)}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
mkdir "$root"
for dataset in GoogleLocal ML-20M YouTube Flickr; do
    bash run-python.sh improved/prepare.py --dataset "$dataset" --root "$root" \
        2>&1 | tee "$root/$dataset-train.log"
    bash run-python.sh improved/evaluate.py --dataset "$dataset" --root "$root" \
        2>&1 | tee "$root/$dataset-eval.log"
done
env/bin/python improved/summarize.py "$root"
