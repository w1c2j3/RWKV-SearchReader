#!/bin/bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="${REPO_ROOT}/src"
export SEARCH_READER_STATE_CACHE="${REPO_ROOT}/runs/router-state-v1/triton"
PEFT_PYTHON="${RWKV_PEFT_PYTHON:-${REPO_ROOT}/.venv/bin/python}"
exec "${PEFT_PYTHON}" "${REPO_ROOT}/scripts/train_search_router.py" --output "${REPO_ROOT}/runs/router-state-v6r2" --serve-state "${REPO_ROOT}/runs/router-state-v6r2/best-state.pth" --port 18237 --served-model-name rwkv7-g1j-1.5b-search-router-state-v6r2
