#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$HOME/work/lmcache-graphlb/LMCache-cu130"
MODE="${1:-${GRAPHLB_PLATFORM_MODE:-wsl-development-only}}"

cd "$PROJECT_ROOT"

activate_venv() {
    local preferred="$1"
    if [[ -f "$preferred/bin/activate" ]]; then
        source "$preferred/bin/activate"
    elif [[ -f ".venv/bin/activate" ]]; then
        source ".venv/bin/activate"
    elif [[ -f ".venv-cu130/bin/activate" ]]; then
        source ".venv-cu130/bin/activate"
    else
        echo "No usable virtual environment found." >&2
        echo "Expected $preferred/bin/activate, .venv/bin/activate, or .venv-cu130/bin/activate." >&2
        return 1
    fi
}

case "$MODE" in
    wsl-cu130-runtime)
        activate_venv ".venv-cu130"
        export CUDA_HOME="$PROJECT_ROOT/.venv-cu130/lib/python3.12/site-packages/nvidia/cu13"
        export PATH="$CUDA_HOME/bin:$PATH"
        export LD_LIBRARY_PATH="$CUDA_HOME/lib:$PROJECT_ROOT/.venv-cu130/lib/python3.12/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
        export CUDA_VISIBLE_DEVICES=0
        export TOKENIZERS_PARALLELISM=false
        export PYTHONHASHSEED=0
        export VLLM_WSL2_ENABLE_PIN_MEMORY=1
        unset VLLM_WSL2_FORCE_COPY_BUFFERS || true
        unset VLLM_USE_V2_MODEL_RUNNER || true
        unset VLLM_USE_V1 || true
        export GRAPHLB_PLATFORM_MODE="wsl-cu130-runtime"
        echo "Activated GraphLB WSL CUDA 13 runtime environment"
        echo "WARNING: This mode is valid only for the tested cu130 stack."
        ;;
    wsl-development-only)
        activate_venv ".venv"
        export CUDA_VISIBLE_DEVICES=0
        export TOKENIZERS_PARALLELISM=false
        unset VLLM_WSL2_ENABLE_PIN_MEMORY || true
        unset VLLM_WSL2_FORCE_COPY_BUFFERS || true
        unset VLLM_USE_V2_MODEL_RUNNER || true
        unset VLLM_USE_V1 || true
        export GRAPHLB_PLATFORM_MODE="wsl-development-only"
        echo "Activated GraphLB development environment"
        echo "WARNING: vLLM/LMCache runtime benchmarks require explicit runtime mode."
        ;;
    *)
        echo "Unknown GRAPHLB_PLATFORM_MODE: $MODE" >&2
        echo "Use one of: wsl-development-only, wsl-cu130-runtime" >&2
        return 2 2>/dev/null || exit 2
        ;;
esac

echo "Python: $(python --version)"
echo "Mode: $GRAPHLB_PLATFORM_MODE"
