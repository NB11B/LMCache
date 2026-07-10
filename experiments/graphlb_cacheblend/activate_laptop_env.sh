#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$HOME/work/lmcache-graphlb/LMCache"
cd "$PROJECT_ROOT"
source "$PROJECT_ROOT/.venv/bin/activate"
export CUDA_HOME=/usr/local/cuda-12.9
export PATH="$CUDA_HOME/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
# Do not enable vLLM UVA views under WSL on this machine.
unset VLLM_WSL2_ENABLE_PIN_MEMORY || true
unset VLLM_USE_V2_MODEL_RUNNER || true
unset VLLM_USE_V1 || true
export GRAPHLB_PLATFORM_MODE="wsl-development-only"
echo "Activated GraphLB development environment"
echo "WARNING: vLLM/LMCache runtime benchmarks are disabled under WSL."
