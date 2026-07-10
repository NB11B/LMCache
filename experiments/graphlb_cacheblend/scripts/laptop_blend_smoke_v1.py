from __future__ import annotations

import contextlib
import os
import time

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig

from lmcache.integration.vllm.utils import ENGINE_NAME
from lmcache.v1.cache_engine import LMCacheEngineBuilder


MODEL_NAME = os.getenv("MODEL_NAME", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
GPU_MEMORY_UTILIZATION = float(os.getenv("GPU_MEMORY_UTILIZATION", "0.70"))
MAX_MODEL_LEN = int(os.getenv("MAX_MODEL_LEN", "2048"))
REPEAT_COUNT = int(os.getenv("REPEAT_COUNT", "30"))
BLEND_SPECIAL_STR = os.getenv("LMCACHE_BLEND_SPECIAL_STR", " [BLEND_SEP] ")


def setup_lmcache_environment() -> None:
    os.environ["LMCACHE_CHUNK_SIZE"] = os.getenv("LMCACHE_CHUNK_SIZE", "64")
    os.environ["LMCACHE_ENABLE_BLENDING"] = "True"
    os.environ["LMCACHE_BLEND_SPECIAL_STR"] = BLEND_SPECIAL_STR
    os.environ["LMCACHE_USE_LAYERWISE"] = "True"
    os.environ["LMCACHE_BLEND_CHECK_LAYERS"] = "1"
    os.environ["LMCACHE_BLEND_RECOMPUTE_RATIOS"] = os.getenv(
        "LMCACHE_BLEND_RECOMPUTE_RATIOS", "0.15"
    )
    os.environ["LMCACHE_LOCAL_CPU"] = "True"
    os.environ["LMCACHE_MAX_LOCAL_CPU_SIZE"] = os.getenv(
        "LMCACHE_MAX_LOCAL_CPU_SIZE", "2"
    )
    os.environ["LMCACHE_EXTRA_CONFIG"] = '{"enable_sparse": false}'


def build_chunks() -> list[str]:
    chunk_a = (
        "The Apollo Guidance Computer was a compact digital computer used "
        "during the Apollo missions. It used integrated circuits, magnetic "
        "core memory, and a priority-based executive to manage spacecraft "
        "navigation and control tasks. "
    ) * REPEAT_COUNT

    chunk_b = (
        "Graph-LB treats a system as a graph of coupled state machines. "
        "Visible node states, edge pressure, temporal lag, residuals, "
        "curvature, and boundary deformation are used to infer hidden "
        "system pressure and route bounded corrective actions. "
    ) * REPEAT_COUNT

    return [chunk_a, chunk_b]


def encode_prompt(tokenizer: AutoTokenizer, parts: list[str]) -> list[int]:
    token_ids: list[int] = []
    if tokenizer.bos_token_id is not None:
        token_ids.append(tokenizer.bos_token_id)

    for index, part in enumerate(parts):
        if index:
            token_ids.extend(
                tokenizer.encode(BLEND_SPECIAL_STR, add_special_tokens=False)
            )
        token_ids.extend(tokenizer.encode(part, add_special_tokens=False))

    return token_ids


@contextlib.contextmanager
def build_llm() -> LLM:
    kv_transfer_config = KVTransferConfig(
        kv_connector="LMCacheConnectorV1",
        kv_role="kv_both",
    )
    llm = LLM(
        model=MODEL_NAME,
        kv_transfer_config=kv_transfer_config,
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        enable_prefix_caching=False,
        enforce_eager=True,
        disable_log_stats=False,
    )
    try:
        yield llm
    finally:
        LMCacheEngineBuilder.destroy(ENGINE_NAME)


def run_generation(
    llm: LLM,
    prompt_token_ids: list[int],
    sampling_params: SamplingParams,
    label: str,
) -> None:
    started = time.perf_counter()
    outputs = llm.generate(
        prompts={"prompt_token_ids": prompt_token_ids},
        sampling_params=sampling_params,
    )
    elapsed = time.perf_counter() - started

    for output in outputs:
        generated_text = output.outputs[0].text
        metrics = output.metrics

        ttft = None
        if metrics is not None:
            first_token_latency = getattr(metrics, "first_token_latency", None)
            if first_token_latency is not None and first_token_latency > 0:
                ttft = first_token_latency
            else:
                first_token_time = getattr(
                    metrics,
                    "first_token_time",
                    getattr(metrics, "first_token_ts", None),
                )
                first_scheduled_time = getattr(
                    metrics,
                    "first_scheduled_time",
                    getattr(metrics, "scheduled_ts", None),
                )
                if first_token_time and first_scheduled_time:
                    ttft = first_token_time - first_scheduled_time
        if ttft is None:
            ttft = float("nan")

        import hashlib
        token_ids = output.outputs[0].token_ids
        token_ids_str = ",".join(map(str, token_ids))
        sha256_hash = hashlib.sha256(token_ids_str.encode("utf-8")).hexdigest()

        print(f"\n[{label}]")
        print(f"Prompt tokens: {len(prompt_token_ids)}")
        print(f"Generated text: {generated_text!r}")
        print(f"Generated token IDs: {token_ids}")
        print(f"Generated token IDs SHA-256: {sha256_hash}")
        print(f"TTFT: {ttft:.6f} seconds")
        print(f"Total generation call: {elapsed:.6f} seconds")


def main() -> None:
    setup_lmcache_environment()

    print("Model:", MODEL_NAME)
    print("GPU memory utilization:", GPU_MEMORY_UTILIZATION)
    print("Maximum model length:", MAX_MODEL_LEN)
    print("Blend separator:", repr(BLEND_SPECIAL_STR))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    chunks = build_chunks()
    system_prompt = (
        "Answer only from the supplied documents. "
        "Use no more than two sentences."
    )
    question = (
        "What common design principle is shared by the Apollo computer "
        "and Graph-LB?"
    )

    warmup_prompt = encode_prompt(tokenizer, ["Nice to meet you. " * 40])
    original_prompt = encode_prompt(
        tokenizer, [system_prompt, chunks[0], chunks[1], question]
    )
    reordered_prompt = encode_prompt(
        tokenizer, [system_prompt, chunks[1], chunks[0], question]
    )

    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=32,
        seed=173,
    )

    with build_llm() as llm:
        run_generation(llm, warmup_prompt, sampling_params, "WARMUP")
        time.sleep(1)
        try:
            from lmcache.v1.compute.blend import LMCBlenderBuilder
            blender = LMCBlenderBuilder.get("vllm-instance")
            blender.reset_history()
        except Exception:
            pass
        run_generation(llm, original_prompt, sampling_params, "ORIGINAL_ORDER")
        time.sleep(1)
        run_generation(llm, reordered_prompt, sampling_params, "REORDERED_CHUNKS")


if __name__ == "__main__":
    main()
