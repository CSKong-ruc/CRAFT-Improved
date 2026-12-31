#!/usr/bin/env bash
# Full instructions and output layout in REPRODUCE.md.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [[ ${1:-} == --setup ]]; then
    bash setup.sh
    shift
fi
if [[ ! -x env/bin/python ]]; then
    echo "No env/bin/python. Start with bash run-experiments.sh --setup smoke" >&2
    exit 1
fi
exec bash run-python.sh fresh.py "$@"
