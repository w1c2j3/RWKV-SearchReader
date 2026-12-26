#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=4
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_PLUGINS=""
export VLLM_RWKV7_WKV_MODE=fp32io16
VLLM_PYTHON="${VLLM_PYTHON:-python3}"
ROUTER_MODEL_PATH="${RWKV_ROUTER_MODEL_PATH:-models/rwkv7-g1j-2.9b-20260831-ctx16384.pth}"
exec "${VLLM_PYTHON}" -m vllm.entrypoints.cli.main serve "${ROUTER_MODEL_PATH}" --host 127.0.0.1 --port 18236 --tokenizer-mode rwkv --trust-request-chat-template --max-model-len 16384 --served-model-name rwkv7-g1j-2.9b-search-router --gpu-memory-utilization 0.12 --max-num-batched-tokens 4096 --max-num-seqs 4 --enforce-eager
