#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
mkdir -p .deps runs
fetch_revision() {
  local dir=.deps/$1 url=https://github.com/$2.git sha=$3
  if [[ ! -d $dir/.git ]]; then
    git init -q "$dir"
    git -C "$dir" remote add origin "$url"
  fi
  if ! git -C "$dir" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$dir" fetch --depth=1 origin "$sha"
    git -C "$dir" checkout --detach FETCH_HEAD
  fi
  [[ $(git -C "$dir" rev-parse HEAD) == "$sha" ]] || { echo "Unexpected revision in $dir"; exit 1; }
  git -C "$dir" diff --quiet HEAD -- || { echo "Local edits in $dir"; exit 1; }
  git -C "$dir" submodule update --init --recursive
}
fetch_revision stanford Aneeshers/live-imitation 4352f4c094b904516494c038967e94f0ba9143ca
fetch_revision karma SRA-VJTI/karma 30578d8ce5a394f9056ff7a9fabdb5e0d9c73946
python3 prepare.py
case ${1:-sources} in
  sources) ;;
  learner|robot|both)
    if [[ $1 != robot ]]; then
      uv venv --allow-existing --python 3.10 .venv
      uv pip install --python .venv/bin/python -r .deps/stanford/requirements-learner.txt \
        'scipy<1.12' 'orbax-checkpoint==0.2.3' 'ml-dtypes==0.2.0' 'tensorstore==0.1.45' \
        nvidia-cuda-runtime-cu12==12.1.105 nvidia-cuda-nvrtc-cu12==12.1.105 \
        nvidia-cuda-cupti-cu12==12.1.105 nvidia-cuda-nvcc-cu12==12.1.105 \
        nvidia-cublas-cu12==12.1.3.1 nvidia-cufft-cu12==11.0.2.54 \
        nvidia-cusolver-cu12==11.4.5.107 nvidia-cusparse-cu12==12.1.0.106 \
        nvidia-nvjitlink-cu12==12.1.105
      YAM_LIBS_ONLY=1 bash run.sh gpu-check
    fi
    if [[ $1 != learner ]]; then
      cd .deps/karma
      ./scripts/build_deps.sh
      UV_HTTP_TIMEOUT=300 python3 "$root/build_diagnostics.py"
      uv pip install --python .venv/bin/python pygame h5py
    fi ;;
  *) echo 'Usage: bash setup.sh [sources|learner|robot|both]'; exit 2 ;;
esac
