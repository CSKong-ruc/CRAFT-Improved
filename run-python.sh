#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/JittorGeometric:$PWD"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export nvcc_path="$PWD/cuda/bin/nvcc"
export cc_path=/usr/bin/g++
export CPLUS_INCLUDE_PATH="$PWD/cuda/targets/x86_64-linux/include"
export LD_LIBRARY_PATH="$PWD/cuda/targets/x86_64-linux/lib:$PWD/cuda/lib"
export conv_opt=1
export use_mkl=0
export cache_name=craft_tgbseq
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
exec env/bin/python "$@"
