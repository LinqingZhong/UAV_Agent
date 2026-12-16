#!/usr/bin/env bash
# Run from the repository on the Jetson. Only the UI port is forwarded to the laptop.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../../.." && pwd)
export GO2_LAB="${GO2_LAB:-$HOME/go2-onboard-lab}"
assets="$GO2_LAB/current"
joint="${GO2_JOINT:-$assets/runs/joint-KJNLh2Ap}"
cd "$repo"
export PYTHONPATH="$repo/src:$repo/robot:$assets/gguf-py:$assets/export-deps:$GO2_LAB/python-deps"
export LD_LIBRARY_PATH="$assets/bin:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "${GO2_PYTHON:-$HOME/anaconda3/envs/vlm_bench/bin/python}" -Bu -m uav_agent.unitree.watch \
  --jetson "$joint" --port 8785 "$@"
