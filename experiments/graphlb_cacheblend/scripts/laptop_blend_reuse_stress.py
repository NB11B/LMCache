from __future__ import annotations

import os
import time

from transformers import AutoTokenizer
from vllm import SamplingParams

from laptop_blend_smoke_v1 import (
    BLEND_SPECIAL_STR,
    MODEL_NAME,
    build_llm,
    encode_prompt,
    run_generation,
    setup_lmcache_environment,
)


REUSE_REPEAT_COUNT = int(os.getenv("REUSE_REPEAT_COUNT", "25"))
CHUNK_REPEAT_COUNT = int(os.getenv("REPEAT_COUNT", "8"))


def repeated(text: str) -> str:
    return text * CHUNK_REPEAT_COUNT


def main() -> None:
    setup_lmcache_environment()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    system_prompt = (
        "Answer only from the supplied documents. "
        "Use no more than two sentences."
    )
    question = (
        "What common design principle is shared by these systems?"
    )
    chunk_a = repeated(
        "The Apollo Guidance Computer used compact, bounded digital control "
        "to manage spacecraft navigation and timing under strict resource "
        "constraints. "
    )
    chunk_b = repeated(
        "Graph-LB models visible node states, edge pressure, temporal lag, "
        "residuals, curvature, and boundary deformation to infer hidden "
        "system pressure. "
    )
    chunk_c = repeated(
        "CacheBlend reuses prior KV cache state while recomputing selected "
        "tokens to preserve generation quality under document reordering. "
    )

    prompt_specs = [
        ("ORIGINAL", [system_prompt, chunk_a, chunk_b, question]),
        ("REORDERED", [system_prompt, chunk_b, chunk_a, question]),
        ("ORIGINAL_AGAIN", [system_prompt, chunk_a, chunk_b, question]),
        ("INSERTED", [system_prompt, chunk_a, chunk_c, chunk_b, question]),
        ("DELETED", [system_prompt, chunk_a, question]),
        ("REORDERED_AGAIN", [system_prompt, chunk_b, chunk_a, question]),
    ]
    prompts = [
        (label, encode_prompt(tokenizer, parts))
        for label, parts in prompt_specs
    ]

    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=16,
        seed=173,
    )

    print("Model:", MODEL_NAME)
    print("Reuse cycles:", REUSE_REPEAT_COUNT)
    print("Chunk repeat count:", CHUNK_REPEAT_COUNT)
    print("Blend separator:", repr(BLEND_SPECIAL_STR))
    for label, token_ids in prompts:
        print(f"{label} prompt tokens: {len(token_ids)}")

    with build_llm() as llm:
        for cycle in range(1, REUSE_REPEAT_COUNT + 1):
            print(f"\n=== REUSE CYCLE {cycle:02d}/{REUSE_REPEAT_COUNT:02d} ===")
            for label, prompt_token_ids in prompts:
                run_generation(
                    llm,
                    prompt_token_ids,
                    sampling_params,
                    f"{label}_CYCLE_{cycle:02d}",
                )
                time.sleep(0.05)


if __name__ == "__main__":
    main()
