# CUDA 13 WSL LocalCPU Pinfix Validation

Platform: WSL2
GPU: RTX 5070 Laptop GPU
PyTorch: 2.11.0+cu130
vLLM: 0.24.0
LMCache base commit: 622e14645aa891502f4618e8f5550a480a6cad60

Fix:

- Keep LocalCPU layerwise retrieval objects pinned after device-side transfer.
- Allow `lookup_unpin()` to perform the one legitimate unpin/release.
- Preserve existing unpin behavior for non-LocalCPU staging objects.

Validation:

- Direct CUDA 13 vLLM UVA reproducer: PASS
- Plain vLLM V2 smoke: PASS
- TinyLlama CacheBlend smoke: PASS
- 10 independent TinyLlama process startup runs: PASS
- Largest safe TinyLlama context stress under model limit: PASS
- Same-process reuse stress: PASS

Same-process reuse stress:

- Test: 25 cycles x 6 prompt variants = 150 reuse requests
- Variants: original, reordered, original again, inserted chunk, deleted chunk, reordered again
- Negative pin warnings: 0
- Double-unpin warnings: 0
- Native allocator failures: 0
- Segfault/core dumps: 0
- Tracebacks: 0

Result: PASS

Notes:

- The previous attempted `REPEAT_COUNT=30` variant exceeded TinyLlama's 2048-token model context limit and was not used as validation evidence.
- Raw model caches, generated output directories, core files, and large binary artifacts are intentionally not included in this commit.
