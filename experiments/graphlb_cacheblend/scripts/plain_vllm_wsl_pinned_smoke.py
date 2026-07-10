from __future__ import annotations

from vllm import LLM, SamplingParams

MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"


def main() -> None:
    llm = LLM(
        model=MODEL,
        max_model_len=1024,
        gpu_memory_utilization=0.50,
        enforce_eager=True,
    )
    params = SamplingParams(
        temperature=0.0,
        max_tokens=32,
        seed=173,
    )
    outputs = llm.generate(
        ["Explain KV caching in one sentence."],
        params,
    )
    print(outputs[0].outputs[0].text)
    print("Plain vLLM V2 smoke test: PASSED")


if __name__ == "__main__":
    main()
