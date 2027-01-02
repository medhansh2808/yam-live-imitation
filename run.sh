#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/.deps:$PWD/.deps/stanford"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
case ${1:-help} in
  gpu-check|benchmark|learner)
    mode=$1
    shift
    py=.venv/bin/python
    libs=$(find "$PWD"/.venv/lib/python*/site-packages/nvidia -name lib -type d -print 2>/dev/null | paste -sd: - || true)
    if [[ -n $libs ]]; then export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
    nvcc_root="$PWD/.venv/lib/python3.10/site-packages/nvidia/cuda_nvcc"
    if [[ -x "$nvcc_root/bin/ptxas" ]]; then
      export PATH="$nvcc_root/bin:$PATH"
      if [[ ${XLA_FLAGS:-} != *xla_gpu_cuda_data_dir* && -f "$nvcc_root/nvvm/libdevice/libdevice.10.bc" ]]; then
        export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_cuda_data_dir=$nvcc_root"
      fi
    fi
    if [[ $mode == gpu-check ]]; then
      exec "$py" - <<'PY'
import ctypes
import os
for name in ["libcudart.so.12", "libcublas.so.12", "libcudnn.so.8",
             "libcufft.so.11", "libcusolver.so.11", "libcusparse.so.12"]:
    lib = ctypes.CDLL(name)
    if name.startswith("libcudart"):
        for sym in ("cudaGetErrorName", "cudaGetErrorString"):
            getattr(lib, sym)
    print("Loaded", name)
if os.environ.get("YAM_LIBS_ONLY") == "1":
    raise SystemExit
import jax
import jax.numpy as jnp
gpu, = jax.devices("gpu")
print("GPU", gpu.device_kind)
with jax.default_device(gpu):
    x = jnp.ones((1, 32, 32, 3), dtype=jnp.float32)
    w = jnp.ones((3, 3, 3, 8), dtype=x.dtype)
    y = jax.lax.conv_general_dilated(x, w, (1, 1), "VALID",
                                    dimension_numbers=("NHWC","HWIO","NHWC"))
    assert float(y.block_until_ready()[0,0,0,0]) == 27
print("PASS: GPU convolution")
PY
    fi
    if [[ $mode == benchmark ]]; then exec "$py" benchmark.py "$@"; fi
    : "${LI_TOKEN:?Set LI_TOKEN on both machines}"
    exec "$py" .deps/single_gpu.py "$@" ;;
  smoke|live|karma)
    mode=$1
    shift
    py=.deps/karma/.venv/bin/python
    if [[ $mode == karma ]]; then
      unset PYTHONPATH YAM_FLASH_TEACH_V1
      if [[ ${1:-} == teach ]]; then
        for arg in "$@"; do
          if [[ $arg == --backend || $arg == --backend=* ]]; then
            shift
            for opt in "$@"; do
              if [[ $opt == --check ]]; then exec "$py" flash_feedback.py "$@"; fi
            done
            exec "$py" flash_teach.py "$@"
          fi
        done
        exec "$py" karma_teach.py "$@"
      fi
      exec .deps/karma/.venv/bin/karma "$@"
    fi
    if [[ $mode == live && ${1:-} != --help && ${1:-} != -h ]]; then : "${LI_TOKEN:?Set LI_TOKEN on both machines}"; fi
    exec "$py" "$mode.py" "$@" ;;
  *) echo "Usage: bash run.sh gpu-check|benchmark|learner|smoke|live|karma [args]"; exit 2 ;;
esac
