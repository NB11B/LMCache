from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Iterator

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from laptop_blend_smoke_v1 import (
    BLEND_SPECIAL_STR,
    GPU_MEMORY_UTILIZATION,
    MAX_MODEL_LEN,
    MODEL_NAME,
    build_llm,
    encode_prompt,
    setup_lmcache_environment,
)


DEFAULT_CYCLES = int(os.getenv("BASELINE_CYCLES", "25"))
CHUNK_REPEAT_COUNT = int(os.getenv("REPEAT_COUNT", "8"))
METRIC_PREFIX = "BENCHMARK_METRIC "


def repeated(text: str) -> str:
    return text * CHUNK_REPEAT_COUNT


def read_wsl_memory() -> dict[str, float | None]:
    values: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, raw_value = line.split(":", 1)
            value = raw_value.strip().split()[0]
            values[key] = int(value)
    except Exception:
        return {
            "host_mem_total_mib": None,
            "host_mem_available_mib": None,
            "host_mem_used_mib": None,
        }

    total = values.get("MemTotal")
    available = values.get("MemAvailable")
    if total is None or available is None:
        used = None
    else:
        used = total - available
    return {
        "host_mem_total_mib": total / 1024 if total is not None else None,
        "host_mem_available_mib": available / 1024 if available is not None else None,
        "host_mem_used_mib": used / 1024 if used is not None else None,
    }


def read_gpu_memory() -> dict[str, float | None]:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        line = result.stdout.strip().splitlines()[0]
        used, total, util = [part.strip() for part in line.split(",")]
        return {
            "gpu_mem_used_mib": float(used),
            "gpu_mem_total_mib": float(total),
            "gpu_utilization_percent": float(util),
        }
    except Exception:
        return {
            "gpu_mem_used_mib": None,
            "gpu_mem_total_mib": None,
            "gpu_utilization_percent": None,
        }


def memory_snapshot() -> dict[str, float | None]:
    snapshot = {}
    snapshot.update(read_wsl_memory())
    snapshot.update(read_gpu_memory())
    return snapshot


def build_prompt_sequence() -> list[tuple[str, list[str]]]:
    system_prompt = (
        "Answer only from the supplied documents. "
        "Use no more than two sentences."
    )
    question = "What common design principle is shared by these systems?"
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
    return [
        ("ORIGINAL", [system_prompt, chunk_a, chunk_b, question]),
        ("REORDERED", [system_prompt, chunk_b, chunk_a, question]),
        ("ORIGINAL_AGAIN", [system_prompt, chunk_a, chunk_b, question]),
        ("INSERTED", [system_prompt, chunk_a, chunk_c, chunk_b, question]),
        ("DELETED", [system_prompt, chunk_a, question]),
        ("REORDERED_AGAIN", [system_prompt, chunk_b, chunk_a, question]),
    ]


@contextlib.contextmanager
def build_full_prefill_llm() -> Iterator[LLM]:
    llm = LLM(
        model=MODEL_NAME,
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        enable_prefix_caching=False,
        enforce_eager=True,
        disable_log_stats=False,
    )
    try:
        yield llm
    finally:
        del llm
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_generation_record(
    llm: LLM,
    prompt_token_ids: list[int],
    sampling_params: SamplingParams,
    label: str,
    mode: str,
    ratio: str | None,
    cycle: int,
    metrics_file,
) -> None:
    before = memory_snapshot()
    started = time.perf_counter()
    outputs = llm.generate(
        prompts={"prompt_token_ids": prompt_token_ids},
        sampling_params=sampling_params,
    )
    elapsed = time.perf_counter() - started
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    after = memory_snapshot()

    output = outputs[0]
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

    import hashlib
    token_ids = output.outputs[0].token_ids
    token_ids_str = ",".join(map(str, token_ids))
    sha256_hash = hashlib.sha256(token_ids_str.encode("utf-8")).hexdigest()

    record = {
        "mode": mode,
        "ratio": ratio,
        "cycle": cycle,
        "label": label,
        "prompt_tokens": len(prompt_token_ids),
        "generated_output": generated_text,
        "output_token_ids": token_ids,
        "output_token_ids_sha256": sha256_hash,
        "ttft_seconds": ttft,
        "total_request_seconds": elapsed,
        "selector_time_seconds": 0.0,
        "memory_before": before,
        "memory_after": after,
    }
    line = json.dumps(record, sort_keys=True)
    print(METRIC_PREFIX + line, flush=True)
    metrics_file.write(line + "\n")
    metrics_file.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("cacheblend", "full-prefill"),
        required=True,
    )
    parser.add_argument("--ratio", default=None)
    parser.add_argument("--cycles", type=int, default=DEFAULT_CYCLES)
    parser.add_argument(
        "--metrics-jsonl",
        type=Path,
        required=True,
    )
    parser.add_argument("--max-tokens", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "cacheblend":
        if args.ratio is None:
            raise SystemExit("--ratio is required for cacheblend mode")
        os.environ["LMCACHE_BLEND_RECOMPUTE_RATIOS"] = args.ratio
        setup_lmcache_environment()
        llm_context = build_llm()
    else:
        if args.ratio is not None:
            raise SystemExit("--ratio must be omitted for full-prefill mode")
        llm_context = build_full_prefill_llm()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    prompts = [
        (label, encode_prompt(tokenizer, parts))
        for label, parts in build_prompt_sequence()
    ]
    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=args.max_tokens,
        seed=173,
    )

    args.metrics_jsonl.parent.mkdir(parents=True, exist_ok=True)
    print("Model:", MODEL_NAME)
    print("Mode:", args.mode)
    print("Ratio:", args.ratio)
    print("Cycles:", args.cycles)
    print("Chunk repeat count:", CHUNK_REPEAT_COUNT)
    print("Maximum model length:", MAX_MODEL_LEN)
    print("GPU memory utilization:", GPU_MEMORY_UTILIZATION)
    print("Blend separator:", repr(BLEND_SPECIAL_STR))
    for label, token_ids in prompts:
        print(f"{label} prompt tokens: {len(token_ids)}")

    with args.metrics_jsonl.open("w", encoding="utf-8") as metrics_file:
        with llm_context as llm:
            for cycle in range(1, args.cycles + 1):
                print(f"\n=== BASELINE CYCLE {cycle:02d}/{args.cycles:02d} ===")
                if args.mode == "cacheblend":
                    try:
                        from pathlib import Path
                        Path("/tmp/graphlb_reset_trigger").touch()
                        print("Triggered GraphLB history reset.")
                    except Exception as e:
                        print(f"Warning: could not reset GraphLB history: {e}")
                for label, prompt_token_ids in prompts:
                    run_generation_record(
                        llm,
                        prompt_token_ids,
                        sampling_params,
                        label,
                        args.mode,
                        args.ratio,
                        cycle,
                        metrics_file,
                    )
                    time.sleep(0.05)


if __name__ == "__main__":
    main()
