#!/bin/bash
# Cloud model: Qwen3.8-27B-FP8 served by vLLM 0.31 on GPUs ${GPUS:-2,3} (tensor parallel 2), OpenAI API on :18000.
# Flags that are required on RTX 4090 (see README §7):
#   --compilation-config mode 0 : the FP8 Marlin kernel fails under torch.compile
#   --max-num-seqs 16           : hybrid (Mamba) model, CUDA-graph capture needs <= 152 sequences
#   VLLM_USE_FLASHINFER_SAMPLER=0 : the system nvcc is too old for FlashInfer's JIT sampler
# All caches live on /shared2 because /data is full. If another user holds memory on the GPUs, lower GPU_UTIL (e.g. 0.78).
cd /shared2/wrp_uav && . venv_vllm/bin/activate
C=/shared2/wrp_uav/cache
export HF_HOME=$C/hf TMPDIR=$C XDG_CACHE_HOME=$C VLLM_CACHE_ROOT=$C/vllm TRITON_CACHE_DIR=$C/triton \
       TORCHINDUCTOR_CACHE_DIR=$C/inductor FLASHINFER_WORKSPACE_BASE=$C/flashinfer CUDA_CACHE_PATH=$C/nv HOME=$C/home
mkdir -p $C/home
export CUDA_VISIBLE_DEVICES=${GPUS:-2,3} VLLM_USE_FLASHINFER_SAMPLER=0
exec vllm serve /shared2/wrp_uav/models/Qwen3.8-27B-FP8 --served-model-name qwen3.8-27b --tensor-parallel-size 2 \
  --max-model-len 32768 --gpu-memory-utilization ${GPU_UTIL:-0.88} --port 18000 --max-num-seqs 16 \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' --limit-mm-per-prompt '{"image": 2, "video": 0}'
