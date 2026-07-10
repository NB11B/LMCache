from __future__ import annotations

import os
import time

from lmcache_vllm.blend_adapter import (
    OfflineKVPreCompute,
    combine_input_prompt_chunks,
)
from lmcache_vllm.vllm import LLM, SamplingParams
import lmcache_vllm


MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "mistralai/Mistral-7B-Instruct-v0.2",
)
GPU_MEMORY_UTILIZATION = float(
    os.getenv("GPU_MEMORY_UTILIZATION", "0.70")
)
MAX_MODEL_LEN = int(os.getenv("MAX_MODEL_LEN", "4096"))
REPEAT_COUNT = int(os.getenv("REPEAT_COUNT", "80"))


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


def run_generation(
    llm: LLM,
    sampling_params: SamplingParams,
    prompt_parts: list[str],
    label: str,
) -> None:
    prompt = combine_input_prompt_chunks(prompt_parts)

    started = time.perf_counter()
    outputs = llm.generate(prompt, sampling_params)
    elapsed = time.perf_counter() - started

    for output in outputs:
        generated_text = output.outputs[0].text
        metrics = output.metrics

        if (
            metrics.first_token_time is not None
            and metrics.first_scheduled_time is not None
        ):
            ttft = (
                metrics.first_token_time
                - metrics.first_scheduled_time
            )
        else:
            ttft = float("nan")

        print(f"\n[{label}]")
        print(f"Generated text: {generated_text!r}")
        print(f"TTFT: {ttft:.6f} seconds")
        print(f"Total generation call: {elapsed:.6f} seconds")


def main() -> None:
    chunks = build_chunks()

    print("Model:", MODEL_NAME)
    print("GPU memory utilization:", GPU_MEMORY_UTILIZATION)
    print("Maximum model length:", MAX_MODEL_LEN)

    llm = LLM(
        model=MODEL_NAME,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        tensor_parallel_size=1,
        max_model_len=MAX_MODEL_LEN,
    )

    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=32,
        seed=173,
    )

    print("\nPrecomputing the two reusable document chunks...")
    precomputer = OfflineKVPreCompute(llm)

    for index, chunk in enumerate(chunks):
        print(f"Precomputing chunk {index}...")
        precomputer.precompute_kv(chunk)

    time.sleep(2)

    system_prompt = (
        "Answer only from the supplied documents. "
        "Use no more than two sentences."
    )

    question = (
        "What common design principle is shared by the Apollo computer "
        "and Graph-LB?"
    )

    run_generation(
        llm=llm,
        sampling_params=sampling_params,
        prompt_parts=[
            system_prompt,
            chunks[0],
            chunks[1],
            question,
        ],
        label="ORIGINAL_ORDER",
    )

    run_generation(
        llm=llm,
        sampling_params=sampling_params,
        prompt_parts=[
            system_prompt,
            chunks[1],
            chunks[0],
            question,
        ],
        label="REORDERED_CHUNKS",
    )

    lmcache_vllm.close_lmcache_engine()


if __name__ == "__main__":
    main()
