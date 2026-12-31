#!/usr/bin/env bash
# Prepare a fresh checkout. Never reset a user's clone, virtualenv or toolkit.
set -euo pipefail
cd "$(dirname "$0")"

for cmd in git patch sha256sum curl flock nvidia-smi /usr/bin/g++; do
    command -v "$cmd" >/dev/null || { echo "Missing prerequisite: $cmd" >&2; exit 1; }
done
if [[ ! -e cuda && ! -L cuda ]]; then
    toolkit=${CUDA_HOME:-/usr/local/cuda-12.6}
    [[ -x "$toolkit/bin/nvcc" ]] || { echo "Set CUDA_HOME to a CUDA toolkit with bin/nvcc." >&2; exit 1; }
    ln -s "$(realpath "$toolkit")" cuda
fi
if [[ ! -d env ]]; then
    "${PYTHON:-python3.12}" -m venv env
    env/bin/python -m pip install -r requirements.lock
else
    echo "Keeping env/. If installation stopped, retry: env/bin/python -m pip install -r requirements.lock"
fi
env/bin/python -m pip check
if [[ ! -d JittorGeometric ]]; then
    staging=$(mktemp -d .upstream.XXXXXXXX)
    git clone --no-checkout https://github.com/AlgRUC/JittorGeometric.git "$staging"
    git -C "$staging" checkout --detach "$(cat upstream-commit.txt)"
    patch --batch -d "$staging" -p1 < jittor-prelu-compat.patch
    mv -T "$staging" JittorGeometric
fi
echo "Checking installed packages, JittorGeometric, CUDA and one visible GPU..."
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" bash run-python.sh fresh_env.py
