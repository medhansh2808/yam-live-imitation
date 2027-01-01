#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/.deps:$PWD/.deps/stanford"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
case ${1:-help} in
  benchmark|learner)
    mode=$1
    shift
    py=.venv/bin/python
    libs=$(find "$PWD"/.venv/lib/python*/site-packages/nvidia -name lib -type d -print 2>/dev/null | paste -sd: - || true)
    if [[ -n $libs ]]; then export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
    if [[ $mode == benchmark ]]; then exec "$py" benchmark.py "$@"; fi
    : "${LI_TOKEN:?Set LI_TOKEN on both machines}"
    exec "$py" .deps/single_gpu.py "$@" ;;
  smoke|live|karma)
    mode=$1
    shift
    py=.deps/karma/.venv/bin/python
    if [[ $mode == karma ]]; then
      unset PYTHONPATH
      exec .deps/karma/.venv/bin/karma "$@"
    fi
    if [[ $mode == live && ${1:-} != --help && ${1:-} != -h ]]; then : "${LI_TOKEN:?Set LI_TOKEN on both machines}"; fi
    exec "$py" "$mode.py" "$@" ;;
  *) echo "Usage: bash run.sh benchmark|learner|smoke|live|karma [args]"; exit 2 ;;
esac
