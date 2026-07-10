# WSL Runtime Incompatibility

This note describes the CUDA 12.9 WSL failure. It does not apply to the separate CUDA 13 worktree documented in `WSL_CU130_RUNTIME.md`.

The laptop's CUDA 12.9 WSL2 environment is valid for GraphLB and LMCache development, but it is not a valid host for vLLM/LMCache serving benchmarks on that stack.

## Affected stack

- WSL2 on Windows
- NVIDIA GeForce RTX 5070 Laptop GPU / Blackwell
- PyTorch 2.11.0+cu129
- vLLM 0.24.0
- CUDA Toolkit 12.9.86
- LMCache editable build at the GraphLB development checkpoint

## Boundary found

The LMCache build succeeds, CUDA compilation succeeds, PyTorch sees the GPU, and ordinary pinned host-to-device copies work. The failure occurs when vLLM creates a UVA-backed accelerator view from a pinned CPU tensor:

```text
vllm.utils.torch_utils.get_accelerator_view_from_cpu_tensor()
torch.ops._C.get_cuda_view_from_cpu_tensor()
free(): invalid pointer
```

This happens without LMCache and without model loading, so it is not a CacheBlend, GraphLB, build, or model issue.

## Evidence to preserve

Committed evidence is under:

```text
experiments/graphlb_cacheblend/evidence/
```

The original run logs also remain under:

```text
outputs/graphlb_cacheblend/smoke/
```

Key files:

- `vllm_uva_view_repro.log`: direct UVA view reproducer aborts in native allocation code.
- `plain_vllm_wsl_pinned*.log`: plain vLLM reaches the V2 runner and then aborts.
- `vllm_runtime_info.txt`: vLLM/PyTorch runtime details.

The pinned-memory control test is intentionally separate: ordinary pinned nonblocking H2D transfer succeeds, but vLLM's UVA view path is unsafe on this machine.

## Policy

Do not run CacheBlend or GraphLB runtime benchmarks under WSL2 on this laptop.

Use this WSL environment for:

- editing and building LMCache;
- implementing GraphLB;
- unit-testing GraphLB mathematics;
- processing traces;
- training or calibrating the graph controller;
- analyzing benchmark outputs.

Use native Linux for:

- plain vLLM serving;
- TinyLlama LMCache smoke tests;
- fixed CacheBlend runtime measurements;
- GraphLB shadow mode;
- full benchmark matrices.

The normal activation script deliberately unsets `VLLM_WSL2_ENABLE_PIN_MEMORY`. Do not re-enable it for routine runs. Keep the UVA reproducer as evidence for an upstream bug report only.

## Native Ubuntu validation order

On native Ubuntu 24.04 with the same repository commits and dependency pins:

1. Verify `nvidia-smi`.
2. Verify `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`.
3. Run `python experiments/graphlb_cacheblend/scripts/vllm_uva_view_repro.py`.
4. Run plain vLLM.
5. Run TinyLlama LMCache smoke.
6. Run fixed 15 percent CacheBlend.
7. Run GraphLB shadow mode.
8. Run the full benchmark matrix.

Only tag a functioning benchmark baseline after the native Linux runtime path passes.
