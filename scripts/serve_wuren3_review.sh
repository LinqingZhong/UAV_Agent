#!/bin/bash
# The wuren3 review model: their own qwen/qwen_server.py with Qwen2.5-3B-Instruct on 127.0.0.1:5014 (GPU ${GPU:-1}).
source "$(dirname "$0")/env.sh"
cd "$WUREN3_REF"
CUDA_VISIBLE_DEVICES=${GPU:-1} exec /shared2/wrp_uav/venv_vllm/bin/python qwen/qwen_server.py \
  --model-path /shared2/wrp_uav/models/Qwen2.5-3B-Instruct --host 127.0.0.1 --port 5014 --device cuda:0
