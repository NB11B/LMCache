# WSL CUDA 13 Runtime Path

This branch records the WSL runtime path that works on the RTX 5070 Laptop stack.

## Result

The CUDA 12.9 environment failed in vLLM's UVA view path with native allocator corruption. A disposable CUDA 13 environment changed that result:

- `torch==2.11.0+cu130`
- `vllm==0.24.0`
- `VLLM_WSL2_ENABLE_PIN_MEMORY=1`
- `vllm.utils.torch_utils.get_accelerator_view_from_cpu_tensor(...)`

The direct reproducer completed normally:

```text
is_uva_available: True
CPU pinned: True
UVA view: cuda:0 torch.Size([16]) torch.int64
```

Plain vLLM V2 and a TinyLlama LMCache CacheBlend smoke test also completed under WSL in the CUDA 13 worktree.

## Worktree

Use a separate source tree so CUDA 13 extension build outputs do not overwrite the CUDA 12.9 development checkout:

```bash
cd "$HOME/work/lmcache-graphlb"
git worktree add -b graphlb-cacheblend-cu130-wsl LMCache-cu130 graphlb-cacheblend-laptop-v1
cd LMCache-cu130
```

## Environment setup

Create the env:

```bash
uv venv --python 3.12 --seed .venv-cu130
source .venv-cu130/bin/activate
uv pip install vllm==0.24.0 \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  --index-strategy unsafe-best-match
uv pip install ninja packaging 'setuptools>=77.0.3,<81.0.0' setuptools_scm wheel
```

Pin the CUDA compiler toolchain family to CUDA 13.0. The initial resolver selected mixed CUDA 13.0, 13.2, and 13.3 packages, which failed extension compilation.

```bash
uv pip install \
  nvidia-cuda-runtime==13.0.96 \
  nvidia-cuda-nvcc==13.0.88 \
  nvidia-cuda-crt==13.0.88 \
  nvidia-nvvm==13.0.88
```

Then build LMCache:

```bash
export CC=gcc-12
export CXX=g++-12
export MAX_JOBS=2
export TORCH_CUDA_ARCH_LIST="12.0"
export ENABLE_CXX11_ABI=1
export LMCACHE_CUDA_MAJOR=13
export CUDA_HOME="$PWD/.venv-cu130/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$PWD/.venv-cu130/lib/python3.12/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
uv pip install -e . --no-build-isolation -v
```

## vLLM registration patch

LMCache CacheBlend V1 requires vLLM to register the loaded model before the KV connector initializes. Apply the project helper after installing vLLM:

```bash
python experiments/graphlb_cacheblend/scripts/patch_vllm_lmcache_registration.py
```

This is the same ad-hoc integration step documented by LMCache's `examples/blend_kv_v1/README.md`, adjusted for vLLM 0.24.0 where KV transfer initialization occurs in `initialize_from_config`.

## Activation

Default mode remains development-only:

```bash
source experiments/graphlb_cacheblend/activate_laptop_env.sh
```

Runtime mode is explicit:

```bash
source experiments/graphlb_cacheblend/activate_laptop_env.sh wsl-cu130-runtime
```

That mode sets:

```text
GRAPHLB_PLATFORM_MODE=wsl-cu130-runtime
VLLM_WSL2_ENABLE_PIN_MEMORY=1
CUDA_HOME=.venv-cu130/lib/python3.12/site-packages/nvidia/cu13
```

It also unsets the legacy runner overrides.

## Validation logs

Committed evidence:

- `evidence/cu130_uva_view_repro.log`
- `evidence/cu130_plain_vllm_wsl_pinned.log`
- `evidence/tinyllama_lmcache_cu130_wsl.log`
- `evidence/cu130_import_verification.txt`

The TinyLlama smoke used `REPEAT_COUNT=15` because `REPEAT_COUNT=30` exceeded the 2048-token context limit.

Remaining warning to investigate before benchmark use:

- LMCache reports repeated negative `MemoryObj` pin-count warnings during the TinyLlama CacheBlend run.

The run exits normally, but this warning should be treated as a correctness/stability issue before using this path for benchmark-quality results.
