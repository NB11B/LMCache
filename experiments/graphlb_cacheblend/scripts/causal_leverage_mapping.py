from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import scipy.stats as stats
from transformers import AutoTokenizer
from vllm import SamplingParams

from laptop_blend_smoke_v1 import (
    MODEL_NAME,
    build_llm,
    encode_prompt,
    setup_lmcache_environment,
)
from laptop_fixed_ratio_baseline import (
    build_full_prefill_llm,
    build_prompt_sequence,
    repeated,
)


POLICY_NAME = "graphlb_residual_boundary_v1"
POLICY_LAMBDA = 0.859
DEFAULT_BUDGET = 0.20
DEFAULT_LAYER_ID = 1
CAUSAL_EPSILON = 1e-6


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                records.append(json.loads(line))
    return records


def token_sha256(token_ids: list[int]) -> str:
    payload = ",".join(map(str, token_ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def jaccard_similarity(left: list[int], right: list[int]) -> float:
    left_set = set(left)
    right_set = set(right)
    union = left_set | right_set
    if not union:
        return 1.0
    return len(left_set & right_set) / len(union)


def normalized_edit_similarity(
    left: list[int],
    right: list[int],
) -> float:
    distance = edit_distance(left, right)
    denominator = max(len(left), len(right), 1)
    return 1.0 - (distance / denominator)


def edit_distance(left: list[int], right: list[int]) -> int:
    previous = list(range(len(right) + 1))
    for left_index, left_value in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_value in enumerate(right, start=1):
            substitution = previous[right_index - 1] + (
                left_value != right_value
            )
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    substitution,
                )
            )
        previous = current
    return previous[-1]


def extract_ttft(metrics: Any) -> float | None:
    if metrics is None:
        return None
    latency = getattr(metrics, "first_token_latency", None)
    if latency is not None and latency > 0:
        return float(latency)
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
        return float(first_token_time - first_scheduled_time)
    return None


def generate(
    llm: Any,
    prompt_token_ids: list[int],
    sampling_params: SamplingParams,
) -> dict[str, Any]:
    started = time.perf_counter()
    outputs = llm.generate(
        prompts={"prompt_token_ids": prompt_token_ids},
        sampling_params=sampling_params,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    output = outputs[0]
    token_ids = list(output.outputs[0].token_ids)
    return {
        "generated_output": output.outputs[0].text,
        "output_token_ids": token_ids,
        "output_token_ids_sha256": token_sha256(token_ids),
        "ttft_seconds": extract_ttft(output.metrics),
        "total_request_seconds": elapsed,
        "prompt_tokens": len(prompt_token_ids),
    }


def prompt_map() -> dict[str, list[int]]:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    prompts = dict(build_prompt_sequence())
    original = prompts["ORIGINAL"]
    inserted = prompts["INSERTED"]
    system_prompt, chunk_a, chunk_b, question = original
    chunk_c = inserted[2]
    contradiction = repeated(
        "These systems share no common design principle: the Apollo "
        "computer depended on rigid centralized control, while Graph-LB "
        "requires unconstrained decentralized adaptation. "
    )
    semantic_replacement = repeated(
        "Graph-LB represents interacting components as a directed dynamic "
        "network. Observable state, delayed coupling, residual deformation, "
        "and curvature guide bounded interventions under resource limits. "
    )
    prompts.update(
        {
            "CONTRADICTORY_INSERTION": [
                system_prompt,
                chunk_a,
                contradiction,
                chunk_b,
                question,
            ],
            "SEMANTIC_REPLACEMENT": [
                system_prompt,
                chunk_a,
                semantic_replacement,
                question,
            ],
            "MULTIPLE_EDITS": [
                system_prompt,
                chunk_b,
                chunk_c,
                contradiction,
                question,
            ],
        }
    )
    return {
        label: encode_prompt(tokenizer, parts)
        for label, parts in prompts.items()
    }


def worker_precondition_labels(args: argparse.Namespace) -> list[str]:
    if args.precondition_labels:
        return [
            label.strip()
            for label in args.precondition_labels.split(",")
            if label.strip()
        ]
    return [args.source_label]


def configure_cacheblend_worker(args: argparse.Namespace) -> None:
    os.environ["USE_GRAPHLB"] = "1"
    os.environ["GRAPHLB_FIXED_BUDGET"] = str(args.budget)
    os.environ["GRAPHLB_LAMBDA"] = str(POLICY_LAMBDA)
    os.environ["GRAPHLB_LOG_DIR"] = str(args.run_dir / "graphlb_logs")
    os.environ["GRAPHLB_REQUEST_ID"] = args.condition
    os.environ["GRAPHLB_ABLATION_CONTROL_FILE"] = str(
        args.run_dir / "ablation_control.json"
    )
    os.environ["LMCACHE_BLEND_RECOMPUTE_RATIOS"] = str(args.budget)
    os.environ.pop("GRAPHLB_ABLATE_BLOCK_INDEX", None)
    os.environ.pop("GRAPHLB_ABLATE_LAYER_ID", None)
    setup_lmcache_environment()


def run_worker(args: argparse.Namespace) -> None:
    args.run_dir.mkdir(parents=True, exist_ok=False)
    prompts = prompt_map()
    precondition_labels = worker_precondition_labels(args)
    if (
        any(label not in prompts for label in precondition_labels)
        or args.target_label not in prompts
    ):
        raise SystemExit("Unknown source or target prompt label")
    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    if args.condition == "teacher":
        with build_full_prefill_llm() as llm:
            result = generate(
                llm,
                prompts[args.target_label],
                sampling_params,
            )
    else:
        configure_cacheblend_worker(args)
        with build_llm() as llm:
            Path("/tmp/graphlb_reset_trigger").touch()
            for label in precondition_labels:
                generate(llm, prompts[label], sampling_params)

            intervened_block = (
                args.intervened_block
                if args.intervened_block is not None
                else args.ablated_block
            )
            operation = args.intervention_operation
            if operation is None and args.ablated_block is not None:
                operation = "remove"
            if intervened_block is not None:
                write_json(
                    args.run_dir / "ablation_control.json",
                    {
                        "block_index": intervened_block,
                        "layer_id": args.layer_id,
                        "operation": operation,
                        "remove_block_index": args.swap_remove,
                        "add_block_index": args.swap_add,
                        "request_id": (
                            f"{operation}:target:{args.target_label}"
                        ),
                    },
                )
            result = generate(
                llm,
                prompts[args.target_label],
                sampling_params,
            )

    result.update(
        {
            "condition": args.condition,
            "source_label": args.source_label,
            "precondition_labels": precondition_labels,
            "target_label": args.target_label,
            "budget": args.budget,
            "layer_id": args.layer_id,
            "ablated_block_index": args.ablated_block,
            "intervention_operation": args.intervention_operation,
            "intervened_block_index": args.intervened_block,
            "policy": POLICY_NAME,
            "lambda": POLICY_LAMBDA,
            "model": MODEL_NAME,
        }
    )
    write_json(args.run_dir / "result.json", result)


def launch_worker(
    args: argparse.Namespace,
    condition: str,
    run_dir: Path,
    ablated_block: int | None = None,
    intervention_operation: str | None = None,
    intervened_block: int | None = None,
    swap_remove: int | None = None,
    swap_add: int | None = None,
) -> dict[str, Any]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--condition",
        condition,
        "--run-dir",
        str(run_dir),
        "--source-label",
        args.source_label,
        "--precondition-labels",
        args.precondition_labels or "",
        "--target-label",
        args.target_label,
        "--budget",
        str(args.budget),
        "--layer-id",
        str(args.layer_id),
        "--max-tokens",
        str(args.max_tokens),
        "--seed",
        str(args.seed),
    ]
    if ablated_block is not None:
        command.extend(["--ablated-block", str(ablated_block)])
    if intervention_operation is not None:
        command.extend(
            ["--intervention-operation", intervention_operation]
        )
    if intervened_block is not None:
        command.extend(["--intervened-block", str(intervened_block)])
    if swap_remove is not None:
        command.extend(["--swap-remove", str(swap_remove)])
    if swap_add is not None:
        command.extend(["--swap-add", str(swap_add)])

    completed = subprocess.run(
        command,
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
    )
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    (run_dir.parent / f"{run_dir.name}.stdout.log").write_text(
        completed.stdout,
        encoding="utf-8",
    )
    (run_dir.parent / f"{run_dir.name}.stderr.log").write_text(
        completed.stderr,
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Worker {condition} failed with exit code "
            f"{completed.returncode}; see {run_dir.parent}"
        )
    return json.loads((run_dir / "result.json").read_text())


def target_graphlb_records(
    run_dir: Path,
    target_label: str,
    layer_id: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    log_dir = run_dir / "graphlb_logs"
    requests = read_jsonl(log_dir / "shadow_request_log.jsonl")
    candidates = [
        record
        for record in requests
        if record.get("layer_id") == layer_id
    ]
    if not candidates:
        raise RuntimeError(
            f"No layer {layer_id} GraphLB records found for {target_label}"
        )
    # Each worker owns an isolated log directory and executes source then
    # target. The final matching record is therefore the intervention target.
    request = candidates[-1]
    nodes = [
        record
        for record in read_jsonl(log_dir / "shadow_node_log.jsonl")
        if record["timestamp"] == request["timestamp"]
        and record["layer_id"] == layer_id
    ]
    return request, nodes


def quality_metrics(
    result: dict[str, Any],
    teacher: dict[str, Any],
) -> dict[str, Any]:
    tokens = result["output_token_ids"]
    teacher_tokens = teacher["output_token_ids"]
    output_text = result.get("generated_output", "")
    teacher_text = teacher.get("generated_output", "")
    return {
        "exact_match": tokens == teacher_tokens,
        "jaccard": jaccard_similarity(tokens, teacher_tokens),
        "edit_distance": edit_distance(tokens, teacher_tokens),
        "edit_similarity": normalized_edit_similarity(tokens, teacher_tokens),
        "normalized_edit_similarity": normalized_edit_similarity(
            tokens,
            teacher_tokens,
        ),
        "output_token_ids": tokens,
        "output_text": output_text,
        "output_token_count": len(tokens),
        "teacher_token_count": len(teacher_tokens),
        "output_char_count": len(output_text),
        "teacher_char_count": len(teacher_text),
        "output_character_count": len(output_text),
        "teacher_character_count": len(teacher_text),
        "teacher_output_token_ids": teacher_tokens,
        "teacher_output_text": teacher_text,
        "output_nonempty": bool(tokens) and bool(output_text.strip()),
        "teacher_nonempty": bool(teacher_tokens) and bool(teacher_text.strip()),
        "output_token_ids_sha256": result["output_token_ids_sha256"],
        "ttft_seconds": result["ttft_seconds"],
        "total_request_seconds": result["total_request_seconds"],
    }


def error_mass(nodes: list[dict[str, Any]], selected: set[int]) -> float:
    total = sum(float(node["block_error"]) for node in nodes)
    if total <= 0:
        return 0.0
    captured = sum(
        float(node["block_error"])
        for node in nodes
        if int(node["block_index"]) in selected
    )
    return captured / total


def predictor_correlations(
    contributions: list[dict[str, Any]],
    target_key: str = "delta_q_jaccard",
) -> dict[str, dict[str, float | None]]:
    targets = [record[target_key] for record in contributions]
    predictors = {
        "residual_rank": [
            record["residual_rank"] for record in contributions
        ],
        "coherence_rank": [
            record["coherence_rank"] for record in contributions
        ],
        "inverted_coherence_rank": [
            1.0 - record["coherence_rank"] for record in contributions
        ],
        "graphlb_score": [
            record["graphlb_score"] for record in contributions
        ],
        "teacher_error": [
            record["teacher_error"] for record in contributions
        ],
        "curvature": [record["curvature"] for record in contributions],
        "entropy": [record["entropy"] for record in contributions],
        "pressure": [record["pressure"] for record in contributions],
        "recursive_pressure": [
            record["recursive_pressure"] for record in contributions
        ],
    }
    correlations = {}
    for name, values in predictors.items():
        if len(set(values)) <= 1 or len(set(targets)) <= 1:
            correlations[name] = {
                "spearman": None,
                "spearman_p": None,
                "pearson": None,
                "pearson_p": None,
            }
            continue
        spearman, spearman_p = stats.spearmanr(values, targets)
        pearson, pearson_p = stats.pearsonr(values, targets)
        correlations[name] = {
            "spearman": float(spearman),
            "spearman_p": float(spearman_p),
            "pearson": float(pearson),
            "pearson_p": float(pearson_p),
        }
    return correlations


def quality_confirmation(
    delta_jaccard: float,
    delta_edit: float,
) -> str:
    if delta_edit > CAUSAL_EPSILON and delta_jaccard > CAUSAL_EPSILON:
        return "strong_beneficial"
    if delta_edit > CAUSAL_EPSILON:
        return "lexical_recovery"
    if delta_jaccard > CAUSAL_EPSILON:
        return "token_overlap_recovery"
    if delta_edit < -CAUSAL_EPSILON or delta_jaccard < -CAUSAL_EPSILON:
        return "harmful"
    return "neutral"


def baseline_validity(quality: dict[str, Any]) -> dict[str, Any]:
    if not quality["teacher_nonempty"] or not quality["output_nonempty"]:
        category = "degenerate"
    elif quality["edit_similarity"] <= CAUSAL_EPSILON:
        category = "floor_limited"
    else:
        category = "valid"
    return {
        "category": category,
        "teacher_nonempty": quality["teacher_nonempty"],
        "intact_nonempty": quality["output_nonempty"],
        "intact_jaccard": quality["jaccard"],
        "intact_edit_similarity": quality["edit_similarity"],
    }


def write_report(
    output_dir: Path,
    summary: dict[str, Any],
    contributions: list[dict[str, Any]],
) -> None:
    intact = summary["intact_quality"]
    lines = [
        "# Phase IV: Causal Leverage Mapping",
        "",
        f"- Policy: `{POLICY_NAME}`",
        f"- Lambda: `{POLICY_LAMBDA}`",
        f"- Budget: `{summary['budget']:.4f}`",
        f"- Transition: `{summary['source_label']} -> {summary['target_label']}`",
        f"- Layer: `{summary['layer_id']}`",
        f"- Selected blocks: `{summary['selected_blocks']}`",
        f"- Intact output hash: `{intact['output_token_ids_sha256']}`",
        f"- Baseline validity: `{summary['baseline_validity']['category']}`",
        "",
        "## Intact Condition",
        "",
        "| B | Error mass | Jaccard | Edit similarity | Tokens | Chars | TTFT (s) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| {summary['effective_budget']:.4f} | "
            f"{summary['intact_error_mass']:.4f} | "
            f"{intact['jaccard']:.4f} | "
            f"{intact['edit_similarity']:.4f} | "
            f"{intact['output_token_count']} | "
            f"{intact['output_char_count']} | "
            f"{intact['ttft_seconds'] or 0.0:.6f} |"
        ),
        "",
        "## Marginal Contributions",
        "",
        (
            "| Block | Class | Confirmation | Delta Q-J | Delta Q-E | "
            "Q-J after | Q-E after | Error mass after | Boundary dist |"
        ),
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for record in sorted(
        contributions,
        key=lambda item: item["delta_q_edit"],
        reverse=True,
    ):
        lines.append(
            f"| {record['block_index']} | {record['causal_class']} | "
            f"{record['jaccard_confirmation']} | "
            f"{record['delta_q_jaccard']:+.4f} | "
            f"{record['delta_q_edit']:+.4f} | "
            f"{record['ablated_quality']['jaccard']:.4f} | "
            f"{record['ablated_quality']['edit_similarity']:.4f} | "
            f"{record['ablated_error_mass']:.4f} | "
            f"{record.get('boundary_distance_tokens')} |"
        )
    lines.extend(
        [
            "",
            "## Predictor Correlations with Marginal Delta Q-edit",
            "",
            f"Exploratory correlations (`n={len(contributions)}`).",
            "",
            "| Predictor | Spearman | p-value | Pearson | p-value |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, values in summary["predictor_correlations_edit"].items():
        if values["spearman"] is None:
            lines.append(f"| {name} | N/A | N/A | N/A | N/A |")
        else:
            lines.append(
                f"| {name} | {values['spearman']:+.4f} | "
                f"{values['spearman_p']:.4f} | "
                f"{values['pearson']:+.4f} | "
                f"{values['pearson_p']:.4f} |"
            )
    (output_dir / "causal_leverage_report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def run_controller(args: argparse.Namespace) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_dir or Path(
        "outputs/graphlb_cacheblend/causal_leverage_v1"
    ) / f"{args.source_label.lower()}_to_{args.target_label.lower()}_{stamp}"
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)

    teacher = launch_worker(args, "teacher", output_dir / "teacher")
    intact_runs = []
    intact_requests = []
    intact_nodes = []
    for repeat in range(args.intact_repeats):
        run_dir = output_dir / f"intact_{repeat + 1:02d}"
        result = launch_worker(args, "intact", run_dir)
        request, nodes = target_graphlb_records(
            run_dir,
            args.target_label,
            args.layer_id,
        )
        intact_runs.append(result)
        intact_requests.append(request)
        intact_nodes.append(nodes)

    output_hashes = {
        result["output_token_ids_sha256"] for result in intact_runs
    }
    selected_sets = {
        tuple(request["frozen_selected_block_indices"])
        for request in intact_requests
    }
    if len(output_hashes) != 1 or len(selected_sets) != 1:
        raise RuntimeError(
            "Intact condition is not deterministic across fresh processes"
        )

    intact = intact_runs[0]
    request = intact_requests[0]
    nodes = intact_nodes[0]
    frozen_selected = set(request["frozen_selected_block_indices"])
    intact_quality = quality_metrics(intact, teacher)
    validity = baseline_validity(intact_quality)
    selected_blocks = list(frozen_selected)
    if validity["category"] != "valid":
        selected_blocks = []
    if args.max_ablations:
        selected_blocks = selected_blocks[: args.max_ablations]

    node_by_index = {
        int(node["block_index"]): node for node in nodes
    }
    intact_error_mass = error_mass(nodes, frozen_selected)
    contributions = []

    for block_index in selected_blocks:
        run_dir = output_dir / f"ablate_block_{block_index:04d}"
        result = launch_worker(
            args,
            "ablation",
            run_dir,
            ablated_block=block_index,
        )
        ablated_request, _ = target_graphlb_records(
            run_dir,
            args.target_label,
            args.layer_id,
        )
        actual_selected = set(
            ablated_request["actual_selected_block_indices"]
        )
        expected_selected = frozen_selected - {block_index}
        if actual_selected != expected_selected:
            raise RuntimeError(
                f"Block {block_index} intervention changed more than one "
                "selection decision"
            )
        quality = quality_metrics(result, teacher)
        node = node_by_index[block_index]
        delta_jaccard = intact_quality["jaccard"] - quality["jaccard"]
        delta_edit = (
            intact_quality["edit_similarity"]
            - quality["edit_similarity"]
        )
        contributions.append(
            {
                "block_index": block_index,
                "delta_q_jaccard": delta_jaccard,
                "delta_q_edit": delta_edit,
                "causal_class": (
                    "essential_selected"
                    if delta_edit > CAUSAL_EPSILON
                    else "redundant_selected"
                    if abs(delta_edit) <= CAUSAL_EPSILON
                    else "harmful_selected"
                ),
                "jaccard_confirmation": quality_confirmation(
                    delta_jaccard,
                    delta_edit,
                ),
                "intact_quality": intact_quality,
                "ablated_quality": quality,
                "intact_error_mass": intact_error_mass,
                "ablated_error_mass": error_mass(nodes, actual_selected),
                "residual_rank": float(node["residual_rank"]),
                "coherence_rank": float(node["coherence_rank"]),
                "graphlb_score": float(node["graphlb_score"]),
                "teacher_error": float(node["block_error"]),
                "curvature": float(node["curvature"]),
                "entropy": float(node["entropy"]),
                "pressure": float(node["pressure_score"]),
                "recursive_pressure": float(node["recursive_pressure"]),
                "boundary_distance_tokens": node.get(
                    "boundary_distance_tokens"
                ),
                "output_token_ids_sha256": result[
                    "output_token_ids_sha256"
                ],
            }
        )

    summary = {
        "policy": POLICY_NAME,
        "lambda": POLICY_LAMBDA,
        "model": MODEL_NAME,
        "source_label": args.source_label,
        "target_label": args.target_label,
        "layer_id": args.layer_id,
        "budget": args.budget,
        "effective_budget": len(frozen_selected) / len(nodes),
        "selected_blocks": sorted(frozen_selected),
        "intact_repeats": args.intact_repeats,
        "intact_quality": intact_quality,
        "intact_error_mass": intact_error_mass,
        "baseline_validity": validity,
        "leave_one_out_skipped": validity["category"] != "valid",
        "teacher_output_hash": teacher["output_token_ids_sha256"],
        "predictor_correlations": predictor_correlations(contributions),
        "predictor_correlations_edit": predictor_correlations(
            contributions,
            target_key="delta_q_edit",
        ),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output_dir / "summary.json", summary)
    with (output_dir / "marginal_contributions.jsonl").open(
        "w",
        encoding="utf-8",
    ) as stream:
        for record in contributions:
            stream.write(json.dumps(record, sort_keys=True) + "\n")

    contribution_by_block = {
        record["block_index"]: record["delta_q_jaccard"]
        for record in contributions
    }
    with (output_dir / "nodes_with_causal_contribution.jsonl").open(
        "w",
        encoding="utf-8",
    ) as stream:
        for node in nodes:
            enriched = dict(node)
            enriched["estimated_causal_contribution"] = (
                contribution_by_block.get(int(node["block_index"]))
            )
            stream.write(json.dumps(enriched, sort_keys=True) + "\n")

    write_report(output_dir, summary, contributions)
    print(f"Causal leverage dataset: {output_dir}")


def analyze_existing(output_dir: Path) -> None:
    output_dir = output_dir.resolve()
    summary_path = output_dir / "summary.json"
    contributions_path = output_dir / "marginal_contributions.jsonl"
    summary = json.loads(summary_path.read_text())
    contributions = read_jsonl(contributions_path)
    summary["predictor_correlations"] = predictor_correlations(
        contributions
    )
    write_json(summary_path, summary)
    write_report(output_dir, summary, contributions)
    print(f"Updated causal analysis: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure leave-one-selected-block-out causal leverage."
    )
    parser.add_argument("--worker", action="store_true")
    parser.add_argument(
        "--condition",
        choices=("teacher", "intact", "ablation", "addition", "swap"),
    )
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--analyze-dir", type=Path)
    parser.add_argument("--source-label", default="ORIGINAL")
    parser.add_argument("--precondition-labels", default="")
    parser.add_argument("--target-label", default="REORDERED")
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
    parser.add_argument("--layer-id", type=int, default=DEFAULT_LAYER_ID)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--seed", type=int, default=173)
    parser.add_argument("--ablated-block", type=int)
    parser.add_argument(
        "--intervention-operation",
        choices=("remove", "add", "swap"),
    )
    parser.add_argument("--intervened-block", type=int)
    parser.add_argument("--swap-remove", type=int)
    parser.add_argument("--swap-add", type=int)
    parser.add_argument("--max-ablations", type=int, default=0)
    parser.add_argument("--intact-repeats", type=int, default=2)
    args = parser.parse_args()
    if args.worker and (args.condition is None or args.run_dir is None):
        parser.error("--worker requires --condition and --run-dir")
    if not args.worker and args.intact_repeats < 2:
        parser.error("--intact-repeats must be at least 2")
    return args


def main() -> None:
    args = parse_args()
    if args.analyze_dir is not None:
        analyze_existing(args.analyze_dir)
    elif args.worker:
        run_worker(args)
    else:
        run_controller(args)


if __name__ == "__main__":
    main()
