from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path
from typing import Any


HIT_RE = re.compile(
    r"Total tokens (?P<total>\d+), "
    r"Inference Engine computed tokens: (?P<computed>\d+), "
    r"LMCache hit tokens: (?P<hit>\d+), need to load: (?P<load>\d+)"
)
RETRIEVED_RE = re.compile(
    r"Retrieved (?P<retrieved>\d+) out of (?P<required>\d+) out of total "
    r"(?P<total>\d+) tokens"
)
WARNING_RE = re.compile(r"\b(WARNING|ERROR|Traceback)\b", re.IGNORECASE)
FAILURE_RE = re.compile(
    r"Pin count of MemoryObj.*negative|Double unpin|invalid pointer|"
    r"segmentation fault|core dumped|Traceback",
    re.IGNORECASE,
)


def configured_recompute_tokens(total_tokens: int, ratio: float) -> int:
    return max(int(total_tokens * ratio), 1)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def parse_cacheblend_log(
    path: Path,
    ratio: float,
) -> tuple[list[dict[str, Any]], int, int]:
    hit_records: list[dict[str, int]] = []
    retrieved_records: list[dict[str, int]] = []
    warning_count = 0
    failure_count = 0
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if WARNING_RE.search(line):
                warning_count += 1
            if FAILURE_RE.search(line):
                failure_count += 1
            if hit_match := HIT_RE.search(line):
                hit_records.append(
                    {key: int(value) for key, value in hit_match.groupdict().items()}
                )
            if retrieved_match := RETRIEVED_RE.search(line):
                retrieved_records.append(
                    {
                        key: int(value)
                        for key, value in retrieved_match.groupdict().items()
                    }
                )

    retrieved_iter = iter(retrieved_records)
    merged = []
    for hit in hit_records:
        retrieved = 0
        if hit["hit"] > 0 and hit["load"] > 0:
            try:
                retrieved = next(retrieved_iter)["retrieved"]
            except StopIteration:
                retrieved = 0
        if hit["hit"] > 0:
            recomputed = configured_recompute_tokens(hit["total"], ratio)
            cached = max(hit["total"] - recomputed, 0)
        else:
            recomputed = hit["total"]
            cached = 0
        merged.append(
            {
                "lmcache_total_tokens": hit["total"],
                "inference_engine_computed_tokens": hit["computed"],
                "lmcache_hit_tokens": hit["hit"],
                "need_to_load_tokens": hit["load"],
                "lmcache_loaded_tokens": retrieved,
                "cached_tokens": cached,
                "recomputed_tokens": recomputed,
                "effective_recompute_fraction": (
                    recomputed / hit["total"] if hit["total"] else None
                ),
            }
        )
    return merged, warning_count, failure_count


def parse_full_prefill_log(path: Path) -> tuple[int, int]:
    warning_count = 0
    failure_count = 0
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if WARNING_RE.search(line):
                warning_count += 1
            if FAILURE_RE.search(line):
                failure_count += 1
    return warning_count, failure_count


def numeric_values(records: list[dict[str, Any]], key: str) -> list[float]:
    values = []
    for record in records:
        value = record.get(key)
        if isinstance(value, int | float):
            values.append(float(value))
    return values


def nested_numeric_values(
    records: list[dict[str, Any]],
    parent_key: str,
    key: str,
) -> list[float]:
    values = []
    for record in records:
        parent = record.get(parent_key)
        if isinstance(parent, dict):
            value = parent.get(key)
            if isinstance(value, int | float):
                values.append(float(value))
    return values


def mean_or_none(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def max_or_none(values: list[float]) -> float | None:
    return max(values) if values else None


def summarize_run(
    run_id: str,
    mode: str,
    ratio: str,
    metrics_path: Path,
    log_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records = read_jsonl(metrics_path)
    if mode == "cacheblend":
        cache_records, warning_count, failure_count = parse_cacheblend_log(
            log_path,
            float(ratio),
        )
    else:
        warning_count, failure_count = parse_full_prefill_log(log_path)
        cache_records = [
            {
                "lmcache_total_tokens": record["prompt_tokens"],
                "inference_engine_computed_tokens": record["prompt_tokens"],
                "lmcache_hit_tokens": 0,
                "need_to_load_tokens": 0,
                "cached_tokens": 0,
                "lmcache_loaded_tokens": 0,
                "recomputed_tokens": record["prompt_tokens"],
                "effective_recompute_fraction": 1.0,
            }
            for record in records
        ]

    if len(cache_records) != len(records):
        raise SystemExit(
            f"{run_id}: parsed {len(cache_records)} cache records for "
            f"{len(records)} metric records"
        )

    request_rows = []
    for index, (record, cache_record) in enumerate(
        zip(records, cache_records, strict=True),
        start=1,
    ):
        row = {
            "run_id": run_id,
            "request_index": index,
            "mode": mode,
            "ratio": ratio,
            "cycle": record["cycle"],
            "label": record["label"],
            "prompt_tokens": record["prompt_tokens"],
            "ttft_seconds": record["ttft_seconds"],
            "total_request_seconds": record["total_request_seconds"],
            "selector_time_seconds": record["selector_time_seconds"],
            "generated_output": record["generated_output"],
            "host_mem_used_mib": record["memory_after"].get("host_mem_used_mib"),
            "gpu_mem_used_mib": record["memory_after"].get("gpu_mem_used_mib"),
        }
        row.update(cache_record)
        request_rows.append(row)

    ttft_values = numeric_values(request_rows, "ttft_seconds")
    total_values = numeric_values(request_rows, "total_request_seconds")
    selector_values = numeric_values(request_rows, "selector_time_seconds")
    cached_tokens = sum(row["cached_tokens"] for row in request_rows)
    recomputed_tokens = sum(row["recomputed_tokens"] for row in request_rows)
    denominator = cached_tokens + recomputed_tokens
    summary = {
        "run_id": run_id,
        "mode": mode,
        "ratio": ratio,
        "request_count": len(request_rows),
        "ttft_mean_seconds": mean_or_none(ttft_values),
        "ttft_median_seconds": statistics.median(ttft_values) if ttft_values else None,
        "total_request_mean_seconds": mean_or_none(total_values),
        "total_request_median_seconds": (
            statistics.median(total_values) if total_values else None
        ),
        "selector_time_mean_seconds": mean_or_none(selector_values),
        "cached_tokens": cached_tokens,
        "recomputed_tokens": recomputed_tokens,
        "effective_recompute_fraction": (
            recomputed_tokens / denominator if denominator else None
        ),
        "host_mem_peak_mib": max_or_none(
            nested_numeric_values(records, "memory_after", "host_mem_used_mib")
        ),
        "gpu_mem_peak_mib": max_or_none(
            nested_numeric_values(records, "memory_after", "gpu_mem_used_mib")
        ),
        "warning_count": warning_count,
        "failure_marker_count": failure_count,
    }
    return request_rows, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    all_rows = []
    summaries = []
    for spec in args.run:
        run_id, mode, ratio, metrics, log = spec.split(":", 4)
        rows, summary = summarize_run(
            run_id,
            mode,
            ratio,
            Path(metrics),
            Path(log),
        )
        all_rows.extend(rows)
        summaries.append(summary)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    request_path = args.output_dir / "fixed_ratio_baselines_requests.csv"
    summary_path = args.output_dir / "fixed_ratio_baselines_summary.csv"
    json_path = args.output_dir / "fixed_ratio_baselines_summary.json"

    with request_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(all_rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(all_rows)
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(summaries[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(summaries)
    json_path.write_text(json.dumps(summaries, indent=2, sort_keys=True) + "\n")

    print(f"Wrote {request_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
