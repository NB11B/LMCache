from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import scipy.stats as stats

from causal_leverage_mapping import (
    DEFAULT_BUDGET,
    DEFAULT_LAYER_ID,
    MODEL_NAME,
    POLICY_LAMBDA,
    POLICY_NAME,
    error_mass,
    launch_worker,
    quality_metrics as base_quality_metrics,
    read_jsonl,
    target_graphlb_records,
    write_json,
)


@dataclass(frozen=True)
class Transition:
    name: str
    precondition_labels: tuple[str, ...]
    target_label: str


TRANSITIONS = (
    Transition("reordered", ("ORIGINAL",), "REORDERED"),
    Transition("deleted", ("ORIGINAL",), "DELETED"),
    Transition("inserted", ("ORIGINAL",), "INSERTED"),
    Transition(
        "contradictory_insertion",
        ("ORIGINAL",),
        "CONTRADICTORY_INSERTION",
    ),
    Transition(
        "semantic_replacement",
        ("ORIGINAL",),
        "SEMANTIC_REPLACEMENT",
    ),
    Transition(
        "return_to_prior",
        ("ORIGINAL", "REORDERED"),
        "ORIGINAL",
    ),
    Transition(
        "multiple_simultaneous_edits",
        ("ORIGINAL",),
        "MULTIPLE_EDITS",
    ),
)


def worker_args(
    args: argparse.Namespace,
    transition: Transition,
) -> SimpleNamespace:
    return SimpleNamespace(
        source_label=transition.precondition_labels[-1],
        precondition_labels=",".join(transition.precondition_labels),
        target_label=transition.target_label,
        budget=args.budget,
        layer_id=args.layer_id,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )


def bootstrap_mean_ci(
    values: list[float],
    seed: int,
    samples: int = 2000,
) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "ci_low": None, "ci_high": None}
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 1:
        value = float(array[0])
        return {"mean": value, "ci_low": value, "ci_high": value}
    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        means[index] = np.mean(rng.choice(array, size=len(array), replace=True))
    return {
        "mean": float(np.mean(array)),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
    }


def downstream_quality(
    result: dict[str, Any],
    teacher: dict[str, Any],
) -> dict[str, Any]:
    quality = base_quality_metrics(result, teacher)
    token_ids = list(result["output_token_ids"])
    teacher_token_ids = list(teacher["output_token_ids"])
    denominator = max(len(token_ids), len(teacher_token_ids), 1)
    quality.update(
        {
            "normalized_edit_similarity": 1.0
            - quality["edit_distance"] / denominator,
            "output_token_ids": token_ids,
            "output_token_count": len(token_ids),
            "output_text": result["generated_output"],
            "output_character_count": len(result["generated_output"]),
            "teacher_token_count": len(teacher_token_ids),
            "teacher_character_count": len(teacher["generated_output"]),
            "teacher_output_token_ids": teacher_token_ids,
            "teacher_output_token_ids_sha256": teacher[
                "output_token_ids_sha256"
            ],
            "teacher_output_text": teacher["generated_output"],
        }
    )
    return quality


def intact_validity(
    intact_quality: dict[str, Any],
    teacher: dict[str, Any],
    epsilon: float,
) -> dict[str, Any]:
    teacher_nonempty = bool(
        teacher["output_token_ids"] and teacher["generated_output"].strip()
    )
    intact_nonempty = bool(
        intact_quality["output_token_ids"]
        and intact_quality["output_text"].strip()
    )
    if not intact_nonempty:
        category = "degenerate_baseline"
    elif (
        intact_quality["jaccard"] <= epsilon
        and intact_quality["normalized_edit_similarity"] <= epsilon
    ):
        category = "floor_limited_baseline"
    else:
        category = "valid_causal_baseline"
    return {
        "category": category,
        "teacher_nonempty": teacher_nonempty,
        "intact_nonempty": intact_nonempty,
        "intact_jaccard": intact_quality["jaccard"],
        "intact_edit_similarity": intact_quality[
            "normalized_edit_similarity"
        ],
    }


def predictor_correlations(
    records: list[dict[str, Any]],
    target_key: str,
) -> dict[str, dict[str, float | None]]:
    if not records:
        return {}
    targets = [record[target_key] for record in records]
    predictors = {
        "teacher_error": [record["teacher_error"] for record in records],
        "residual_rank": [record["residual_rank"] for record in records],
        "coherence_rank": [record["coherence_rank"] for record in records],
        "inverted_coherence_rank": [
            1.0 - record["coherence_rank"] for record in records
        ],
        "graphlb_score": [record["graphlb_score"] for record in records],
        "curvature": [record["curvature"] for record in records],
        "entropy": [record["entropy"] for record in records],
        "pressure": [record["pressure"] for record in records],
        "recursive_pressure": [
            record["recursive_pressure"] for record in records
        ],
        "boundary_distance_tokens": [
            record["boundary_distance_tokens"]
            if record["boundary_distance_tokens"] is not None
            else np.nan
            for record in records
        ],
    }
    result = {}
    for name, raw_values in predictors.items():
        pairs = [
            (float(value), float(target))
            for value, target in zip(raw_values, targets)
            if not np.isnan(value) and not np.isnan(target)
        ]
        if len(pairs) < 3:
            result[name] = {
                "n": len(pairs),
                "spearman": None,
                "spearman_p": None,
            }
            continue
        values, paired_targets = zip(*pairs)
        if len(set(values)) <= 1 or len(set(paired_targets)) <= 1:
            result[name] = {
                "n": len(pairs),
                "spearman": None,
                "spearman_p": None,
            }
            continue
        correlation, p_value = stats.spearmanr(values, paired_targets)
        result[name] = {
            "n": len(pairs),
            "spearman": float(correlation),
            "spearman_p": float(p_value),
        }
    return result


def structural_fields(node: dict[str, Any]) -> dict[str, Any]:
    return {
        "teacher_error": float(node["block_error"]),
        "residual_rank": float(node["residual_rank"]),
        "coherence_rank": float(node["coherence_rank"]),
        "graphlb_score": float(node["graphlb_score"]),
        "curvature": float(node["curvature"]),
        "entropy": float(node["entropy"]),
        "pressure": float(node["pressure_score"]),
        "recursive_pressure": float(node["recursive_pressure"]),
        "token_start": int(node["token_start"]),
        "token_end": int(node["token_end"]),
        "token_span": [int(node["token_start"]), int(node["token_end"])],
        "boundary_distance_tokens": node["boundary_distance_tokens"],
        "tokens": node["tokens"],
    }


def ranking_context(
    nodes: list[dict[str, Any]],
    selected: set[int],
) -> dict[int, dict[str, Any]]:
    ordered = sorted(
        nodes,
        key=lambda node: (-float(node["graphlb_score"]), int(node["block_index"])),
    )
    cutoff = min(
        float(node["graphlb_score"])
        for node in nodes
        if int(node["block_index"]) in selected
    )
    context = {}
    for rank, node in enumerate(ordered, start=1):
        index = int(node["block_index"])
        context[index] = {
            "graphlb_rank": rank,
            "selection_cutoff_score": cutoff,
            "distance_below_cutoff": cutoff
            - float(node["graphlb_score"]),
            "left_neighbor_selected": index - 1 in selected,
            "right_neighbor_selected": index + 1 in selected,
        }
    return context


def sample_omitted_blocks(
    nodes: list[dict[str, Any]],
    selected: set[int],
    count: int,
    seed: int,
) -> dict[int, list[str]]:
    omitted = [
        node for node in nodes if int(node["block_index"]) not in selected
    ]
    sources: dict[int, set[str]] = {}

    def add(nodes_to_add: list[dict[str, Any]], source: str) -> None:
        for node in nodes_to_add:
            index = int(node["block_index"])
            sources.setdefault(index, set()).add(source)

    add(
        sorted(omitted, key=lambda node: node["residual_rank"], reverse=True)[
            :count
        ],
        "top_residual",
    )
    add(
        sorted(omitted, key=lambda node: node["coherence_rank"])[:count],
        "top_inverted_coherence",
    )
    add(
        sorted(omitted, key=lambda node: node["block_error"], reverse=True)[
            :count
        ],
        "top_teacher_error",
    )
    rng = random.Random(seed)
    add(rng.sample(omitted, min(count, len(omitted))), "random")
    return {
        index: sorted(source_names)
        for index, source_names in sorted(sources.items())
    }


def classify_remove(delta_q_edit: float, epsilon: float) -> str:
    if delta_q_edit > epsilon:
        return "essential_selected"
    if abs(delta_q_edit) <= epsilon:
        return "redundant_selected"
    return "harmful_selected"


def classify_add(delta_q_edit: float, epsilon: float) -> str:
    if delta_q_edit > epsilon:
        return "missed_critical"
    if abs(delta_q_edit) <= epsilon:
        return "correctly_omitted"
    return "harmful_addition"


def causal_confirmation(
    delta_edit: float,
    delta_jaccard: float,
    epsilon: float,
) -> str:
    if delta_edit < -epsilon or delta_jaccard < -epsilon:
        return "harmful"
    if delta_edit > epsilon and delta_jaccard > epsilon:
        return "strong_beneficial"
    if delta_edit > epsilon and abs(delta_jaccard) <= epsilon:
        return "lexical_recovery"
    if delta_jaccard > epsilon:
        return "token_overlap_recovery"
    return "neutral"


def validate_intact_runs(
    results: list[dict[str, Any]],
    requests: list[dict[str, Any]],
) -> None:
    hashes = {result["output_token_ids_sha256"] for result in results}
    selections = {
        tuple(request["frozen_selected_block_indices"])
        for request in requests
    }
    if len(hashes) != 1 or len(selections) != 1:
        raise RuntimeError(
            "Intact condition was not deterministic across fresh processes"
        )


def write_transition_report(
    directory: Path,
    summary: dict[str, Any],
    removals: list[dict[str, Any]],
    additions: list[dict[str, Any]],
) -> None:
    lines = [
        f"# Causal Map: {summary['transition_type']}",
        "",
        f"- Policy: `{POLICY_NAME}`",
        f"- Lambda: `{POLICY_LAMBDA}`",
        f"- Budget: `{summary['budget']}`",
        f"- Precondition: `{summary['precondition_labels']}`",
        f"- Target: `{summary['target_label']}`",
        f"- Intact Jaccard: `{summary['intact_quality']['jaccard']:.4f}`",
        f"- Intact edit similarity: `{summary['intact_quality']['normalized_edit_similarity']:.4f}`",
        f"- Baseline validity: `{summary['intact_validity']['category']}`",
        f"- Leave-one-out applicable: `{summary['leave_one_out_applicable']}`",
        f"- Selected blocks tested: `{len(summary['selected_blocks_tested'])}` / `{len(summary['selected_blocks'])}`",
        f"- Omitted blocks tested: `{len(summary['omitted_blocks_tested'])}`",
        f"- Partial protocol gate: `{summary['is_partial']}`",
        f"- Essential selected: `{summary['class_counts']['essential_selected']}`",
        f"- Redundant selected: `{summary['class_counts']['redundant_selected']}`",
        f"- Harmful selected: `{summary['class_counts']['harmful_selected']}`",
        f"- Missed critical: `{summary['class_counts']['missed_critical']}`",
        f"- Correctly omitted: `{summary['class_counts']['correctly_omitted']}`",
        f"- Harmful additions: `{summary['class_counts']['harmful_addition']}`",
        f"- Remove Jaccard mean CI: `{summary['remove_delta_q_jaccard_ci']}`",
        f"- Remove edit mean CI: `{summary['remove_delta_q_edit_ci']}`",
        f"- Add Jaccard mean CI: `{summary['add_delta_q_jaccard_ci']}`",
        f"- Add edit mean CI: `{summary['add_delta_q_edit_ci']}`",
        "",
        "## Leave One Out",
        "",
        "| Block | Class | Confirmation | Delta J- | Delta E- | Error | R rank | rho rank | Score | Rank | Below cutoff | Span | Boundary dist |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |",
    ]
    for record in sorted(
        removals,
        key=lambda item: item["delta_q_edit"],
        reverse=True,
    ):
        lines.append(
            f"| {record['block_index']} | {record['causal_class']} | "
            f"{record['causal_confirmation']} | "
            f"{record['delta_q_jaccard']:+.4f} | "
            f"{record['delta_q_edit']:+.4f} | "
            f"{record['teacher_error']:.5g} | {record['residual_rank']:.4f} | "
            f"{record['coherence_rank']:.4f} | {record['graphlb_score']:.4f} | "
            f"{record['graphlb_rank']} | {record['distance_below_cutoff']:+.4f} | "
            f"{record['token_span']} | {record['boundary_distance_tokens']} |"
        )
    lines.extend(
        [
            "",
            "## Add One In",
            "",
            "| Block | Class | Confirmation | Delta J+ | Delta E+ | Samples | Error | R rank | rho rank | Score | Rank | Below cutoff | Span | Boundary dist |",
            "| ---: | :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |",
        ]
    )
    for record in sorted(
        additions,
        key=lambda item: item["delta_q_edit"],
        reverse=True,
    ):
        lines.append(
            f"| {record['block_index']} | {record['causal_class']} | "
            f"{record['causal_confirmation']} | "
            f"{record['delta_q_jaccard']:+.4f} | "
            f"{record['delta_q_edit']:+.4f} | "
            f"{','.join(record['sampling_sources'])} | "
            f"{record['teacher_error']:.5g} | {record['residual_rank']:.4f} | "
            f"{record['coherence_rank']:.4f} | {record['graphlb_score']:.4f} | "
            f"{record['graphlb_rank']} | {record['distance_below_cutoff']:+.4f} | "
            f"{record['token_span']} | {record['boundary_distance_tokens']} |"
        )
    for title, key in (
        ("Spearman Correlations with Delta J-", "remove_jaccard_correlations"),
        ("Spearman Correlations with Delta E-", "remove_edit_correlations"),
    ):
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Predictor | n | Spearman | p-value |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for name, values in summary[key].items():
            correlation = values["spearman"]
            if correlation is None:
                lines.append(f"| {name} | {values['n']} | N/A | N/A |")
            else:
                lines.append(
                    f"| {name} | {values['n']} | {correlation:+.4f} | "
                    f"{values['spearman_p']:.4f} |"
                )
    (directory / "report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def run_transition(
    args: argparse.Namespace,
    transition: Transition,
    directory: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    directory.mkdir(parents=True, exist_ok=False)
    worker = worker_args(args, transition)
    teacher = launch_worker(worker, "teacher", directory / "teacher")

    intact_results = []
    intact_requests = []
    intact_nodes = []
    for repeat in range(args.intact_repeats):
        run_dir = directory / f"intact_{repeat + 1:02d}"
        result = launch_worker(worker, "intact", run_dir)
        request, nodes = target_graphlb_records(
            run_dir,
            transition.target_label,
            args.layer_id,
        )
        intact_results.append(result)
        intact_requests.append(request)
        intact_nodes.append(nodes)
    validate_intact_runs(intact_results, intact_requests)

    intact = intact_results[0]
    request = intact_requests[0]
    nodes = intact_nodes[0]
    node_by_index = {int(node["block_index"]): node for node in nodes}
    selected = set(request["frozen_selected_block_indices"])
    intact_quality = downstream_quality(intact, teacher)
    intact_error_mass = error_mass(nodes, selected)
    rank_context = ranking_context(nodes, selected)
    baseline_validity = intact_validity(
        intact_quality,
        teacher,
        args.epsilon,
    )

    selected_to_test = sorted(selected)
    leave_one_out_applicable = (
        baseline_validity["category"] == "valid_causal_baseline"
    )
    if not leave_one_out_applicable:
        selected_to_test = []
    if args.max_leave:
        selected_to_test = selected_to_test[: args.max_leave]
    removals = []
    for block_index in selected_to_test:
        run_dir = directory / f"remove_{block_index:04d}"
        result = launch_worker(
            worker,
            "ablation",
            run_dir,
            intervention_operation="remove",
            intervened_block=block_index,
        )
        intervention, _ = target_graphlb_records(
            run_dir,
            transition.target_label,
            args.layer_id,
        )
        actual = set(intervention["actual_selected_block_indices"])
        if actual != selected - {block_index}:
            raise RuntimeError(
                f"Remove intervention for block {block_index} changed "
                "more than the requested selection"
            )
        quality = downstream_quality(result, teacher)
        delta_jaccard = intact_quality["jaccard"] - quality["jaccard"]
        delta_edit = (
            intact_quality["normalized_edit_similarity"]
            - quality["normalized_edit_similarity"]
        )
        record = {
            "transition_type": transition.name,
            "operation": "remove",
            "block_index": block_index,
            "delta_q_jaccard": delta_jaccard,
            "delta_q_edit": delta_edit,
            "causal_class": classify_remove(delta_edit, args.epsilon),
            "causal_confirmation": causal_confirmation(
                delta_edit,
                delta_jaccard,
                args.epsilon,
            ),
            "intact_quality": intact_quality,
            "intervention_quality": quality,
            "intact_error_mass": intact_error_mass,
            "intervention_error_mass": error_mass(nodes, actual),
        }
        record.update(structural_fields(node_by_index[block_index]))
        record.update(rank_context[block_index])
        removals.append(record)

    sample_sources = sample_omitted_blocks(
        nodes,
        selected,
        args.omitted_per_strategy,
        args.seed,
    )
    sampled_blocks = list(sample_sources)
    if args.max_add:
        sampled_blocks = sampled_blocks[: args.max_add]
    additions = []
    for block_index in sampled_blocks:
        run_dir = directory / f"add_{block_index:04d}"
        result = launch_worker(
            worker,
            "addition",
            run_dir,
            intervention_operation="add",
            intervened_block=block_index,
        )
        intervention, _ = target_graphlb_records(
            run_dir,
            transition.target_label,
            args.layer_id,
        )
        actual = set(intervention["actual_selected_block_indices"])
        if actual != selected | {block_index}:
            raise RuntimeError(
                f"Add intervention for block {block_index} changed "
                "more than the requested selection"
            )
        quality = downstream_quality(result, teacher)
        delta_jaccard = quality["jaccard"] - intact_quality["jaccard"]
        delta_edit = (
            quality["normalized_edit_similarity"]
            - intact_quality["normalized_edit_similarity"]
        )
        record = {
            "transition_type": transition.name,
            "operation": "add",
            "block_index": block_index,
            "sampling_sources": sample_sources[block_index],
            "delta_q_jaccard": delta_jaccard,
            "delta_q_edit": delta_edit,
            "causal_class": classify_add(delta_edit, args.epsilon),
            "causal_confirmation": causal_confirmation(
                delta_edit,
                delta_jaccard,
                args.epsilon,
            ),
            "intact_quality": intact_quality,
            "intervention_quality": quality,
            "intact_error_mass": intact_error_mass,
            "intervention_error_mass": error_mass(nodes, actual),
        }
        record.update(structural_fields(node_by_index[block_index]))
        record.update(rank_context[block_index])
        additions.append(record)

    class_counts = {
        label: sum(
            record["causal_class"] == label
            for record in removals + additions
        )
        for label in (
            "essential_selected",
            "redundant_selected",
            "harmful_selected",
            "missed_critical",
            "correctly_omitted",
            "harmful_addition",
        )
    }
    summary = {
        "transition_type": transition.name,
        "precondition_labels": list(transition.precondition_labels),
        "target_label": transition.target_label,
        "policy": POLICY_NAME,
        "lambda": POLICY_LAMBDA,
        "budget": args.budget,
        "layer_id": args.layer_id,
        "model": MODEL_NAME,
        "epsilon": args.epsilon,
        "selected_blocks": sorted(selected),
        "sampled_omitted_blocks": sampled_blocks,
        "selected_blocks_tested": selected_to_test,
        "omitted_blocks_tested": sampled_blocks,
        "selected_test_coverage": len(selected_to_test) / len(selected),
        "leave_one_out_applicable": leave_one_out_applicable,
        "is_partial": bool(args.max_leave or args.max_add),
        "intact_quality": intact_quality,
        "intact_validity": baseline_validity,
        "intact_error_mass": intact_error_mass,
        "class_counts": class_counts,
        "remove_delta_q_jaccard_ci": bootstrap_mean_ci(
            [record["delta_q_jaccard"] for record in removals],
            args.seed,
        ),
        "remove_delta_q_edit_ci": bootstrap_mean_ci(
            [record["delta_q_edit"] for record in removals],
            args.seed + 1,
        ),
        "add_delta_q_jaccard_ci": bootstrap_mean_ci(
            [record["delta_q_jaccard"] for record in additions],
            args.seed + 2,
        ),
        "add_delta_q_edit_ci": bootstrap_mean_ci(
            [record["delta_q_edit"] for record in additions],
            args.seed + 3,
        ),
        "remove_jaccard_correlations": predictor_correlations(
            removals,
            "delta_q_jaccard",
        ),
        "remove_edit_correlations": predictor_correlations(
            removals,
            "delta_q_edit",
        ),
        "add_jaccard_correlations": predictor_correlations(
            additions,
            "delta_q_jaccard",
        ),
        "add_edit_correlations": predictor_correlations(
            additions,
            "delta_q_edit",
        ),
    }
    write_json(directory / "summary.json", summary)
    for filename, records in (
        ("leave_one_out.jsonl", removals),
        ("add_one_in.jsonl", additions),
    ):
        with (directory / filename).open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
    write_transition_report(directory, summary, removals, additions)
    return summary, removals, additions


def write_pooled_report(
    output_dir: Path,
    summary: dict[str, Any],
) -> None:
    lines = [
        "# Cross-Transition Causal Leverage Map",
        "",
        f"- Policy: `{POLICY_NAME}`",
        f"- Lambda: `{POLICY_LAMBDA}`",
        f"- Budget: `{summary['budget']}`",
        f"- Transitions completed: `{summary['transitions_completed']}`",
        "",
        "| Transition | Validity | Intact Jaccard | Intact edit | LOO tested | Add tested | Essential | Redundant | Harmful remove | Missed | Correctly omitted | Harmful add |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for transition in summary["transition_summaries"]:
        counts = transition["class_counts"]
        lines.append(
            f"| {transition['transition_type']} | "
            f"{transition['intact_validity']['category']} | "
            f"{transition['intact_quality']['jaccard']:.4f} | "
            f"{transition['intact_quality']['normalized_edit_similarity']:.4f} | "
            f"{len(transition['selected_blocks_tested'])} | "
            f"{len(transition['omitted_blocks_tested'])} | "
            f"{counts['essential_selected']} | "
            f"{counts['redundant_selected']} | "
            f"{counts['harmful_selected']} | "
            f"{counts['missed_critical']} | "
            f"{counts['correctly_omitted']} | "
            f"{counts['harmful_addition']} |"
        )
    lines.extend(
        [
            "",
            "## Mean Delta Quality Confidence Intervals",
            "",
            "| Scope | Metric | Mean | 95% bootstrap low | 95% bootstrap high |",
            "| :--- | :--- | ---: | ---: | ---: |",
        ]
    )
    for transition in summary["transition_summaries"]:
        for scope, metric, key in (
            ("remove", "Jaccard", "remove_delta_q_jaccard_ci"),
            ("remove", "Edit", "remove_delta_q_edit_ci"),
            ("add", "Jaccard", "add_delta_q_jaccard_ci"),
            ("add", "Edit", "add_delta_q_edit_ci"),
        ):
            interval = transition[key]
            if interval["mean"] is not None:
                lines.append(
                    f"| {transition['transition_type']} {scope} | {metric} | "
                    f"{interval['mean']:+.4f} | {interval['ci_low']:+.4f} | "
                    f"{interval['ci_high']:+.4f} |"
                )
    for scope, metric, key in (
        ("remove", "Jaccard", "pooled_remove_jaccard_ci"),
        ("remove", "Edit", "pooled_remove_edit_ci"),
        ("add", "Jaccard", "pooled_add_jaccard_ci"),
        ("add", "Edit", "pooled_add_edit_ci"),
    ):
        interval = summary[key]
        if interval["mean"] is not None:
            lines.append(
                f"| pooled {scope} | {metric} | {interval['mean']:+.4f} | "
                f"{interval['ci_low']:+.4f} | {interval['ci_high']:+.4f} |"
            )
    for title, key in (
        ("Pooled Leave-One-Out Jaccard Correlations", "pooled_remove_jaccard_correlations"),
        ("Pooled Leave-One-Out Edit Correlations", "pooled_remove_edit_correlations"),
        ("Pooled Add-One-In Jaccard Correlations", "pooled_add_jaccard_correlations"),
        ("Pooled Add-One-In Edit Correlations", "pooled_add_edit_correlations"),
    ):
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Predictor | n | Spearman | p-value |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for name, values in summary[key].items():
            if values["spearman"] is None:
                lines.append(f"| {name} | {values['n']} | N/A | N/A |")
            else:
                lines.append(
                    f"| {name} | {values['n']} | "
                    f"{values['spearman']:+.4f} | "
                    f"{values['spearman_p']:.4g} |"
                )
    (output_dir / "cross_transition_report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def aggregate_existing(args: argparse.Namespace) -> None:
    roots = [
        Path(value).resolve()
        for value in args.aggregate_roots.split(",")
        if value.strip()
    ]
    by_transition: dict[
        str,
        tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]],
    ] = {}
    for root in roots:
        for transition in TRANSITIONS:
            directory = root / transition.name
            summary_path = directory / "summary.json"
            leave_path = directory / "leave_one_out.jsonl"
            add_path = directory / "add_one_in.jsonl"
            if summary_path.exists() and leave_path.exists() and add_path.exists():
                by_transition[transition.name] = (
                    json.loads(summary_path.read_text()),
                    read_jsonl(leave_path),
                    read_jsonl(add_path),
                )
    if not by_transition:
        raise SystemExit("No completed transition datasets found")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    transition_summaries = []
    pooled_removals = []
    pooled_additions = []
    for transition in TRANSITIONS:
        completed = by_transition.get(transition.name)
        if completed is None:
            continue
        summary, removals, additions = completed
        summary = dict(summary)
        summary["selected_blocks_tested"] = [
            record["block_index"] for record in removals
        ]
        summary["omitted_blocks_tested"] = [
            record["block_index"] for record in additions
        ]
        summary["selected_test_coverage"] = (
            len(removals) / len(summary["selected_blocks"])
            if summary["selected_blocks"]
            else 0.0
        )
        leave_applicable = summary.get(
            "leave_one_out_applicable",
            summary.get("intact_validity", {}).get("category")
            != "degenerate_baseline",
        )
        summary["leave_one_out_applicable"] = leave_applicable
        summary["is_partial"] = leave_applicable and (
            len(removals) < len(summary["selected_blocks"])
        )
        transition_summaries.append(summary)
        pooled_removals.extend(removals)
        pooled_additions.extend(additions)

    pooled_summary = {
        "policy": POLICY_NAME,
        "lambda": POLICY_LAMBDA,
        "budget": args.budget,
        "layer_id": args.layer_id,
        "model": MODEL_NAME,
        "epsilon": args.epsilon,
        "transitions_completed": [
            summary["transition_type"] for summary in transition_summaries
        ],
        "transition_summaries": transition_summaries,
        "pooled_remove_jaccard_ci": bootstrap_mean_ci(
            [record["delta_q_jaccard"] for record in pooled_removals],
            args.seed,
        ),
        "pooled_remove_edit_ci": bootstrap_mean_ci(
            [record["delta_q_edit"] for record in pooled_removals],
            args.seed + 1,
        ),
        "pooled_add_jaccard_ci": bootstrap_mean_ci(
            [record["delta_q_jaccard"] for record in pooled_additions],
            args.seed + 2,
        ),
        "pooled_add_edit_ci": bootstrap_mean_ci(
            [record["delta_q_edit"] for record in pooled_additions],
            args.seed + 3,
        ),
        "pooled_remove_jaccard_correlations": predictor_correlations(
            pooled_removals,
            "delta_q_jaccard",
        ),
        "pooled_remove_edit_correlations": predictor_correlations(
            pooled_removals,
            "delta_q_edit",
        ),
        "pooled_add_jaccard_correlations": predictor_correlations(
            pooled_additions,
            "delta_q_jaccard",
        ),
        "pooled_add_edit_correlations": predictor_correlations(
            pooled_additions,
            "delta_q_edit",
        ),
        "source_roots": [str(root) for root in roots],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output_dir / "summary.json", pooled_summary)
    for filename, records in (
        ("pooled_leave_one_out.jsonl", pooled_removals),
        ("pooled_add_one_in.jsonl", pooled_additions),
    ):
        with (output_dir / filename).open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
    write_pooled_report(output_dir, pooled_summary)
    print(f"Aggregated causal map: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--aggregate-roots", default="")
    parser.add_argument("--transitions", default="all")
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
    parser.add_argument("--layer-id", type=int, default=DEFAULT_LAYER_ID)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--seed", type=int, default=173)
    parser.add_argument("--intact-repeats", type=int, default=2)
    parser.add_argument("--omitted-per-strategy", type=int, default=5)
    parser.add_argument("--epsilon", type=float, default=1e-6)
    parser.add_argument("--max-leave", type=int, default=0)
    parser.add_argument("--max-add", type=int, default=0)
    args = parser.parse_args()
    if args.intact_repeats < 2:
        parser.error("--intact-repeats must be at least 2")
    if args.aggregate_roots:
        if args.output_dir is None:
            parser.error("--aggregate-roots requires --output-dir")
        aggregate_existing(args)
        return

    transition_by_name = {item.name: item for item in TRANSITIONS}
    if args.transitions == "all":
        transitions = list(TRANSITIONS)
    else:
        names = [name.strip() for name in args.transitions.split(",")]
        unknown = [name for name in names if name not in transition_by_name]
        if unknown:
            parser.error(f"Unknown transitions: {unknown}")
        transitions = [transition_by_name[name] for name in names]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = (
        args.output_dir
        or Path("outputs/graphlb_cacheblend/causal_cross_transition_v1")
        / stamp
    ).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)

    transition_summaries = []
    pooled_removals = []
    pooled_additions = []
    for transition in transitions:
        print(f"=== Transition: {transition.name} ===", flush=True)
        summary, removals, additions = run_transition(
            args,
            transition,
            output_dir / transition.name,
        )
        transition_summaries.append(summary)
        pooled_removals.extend(removals)
        pooled_additions.extend(additions)

    pooled_summary = {
        "policy": POLICY_NAME,
        "lambda": POLICY_LAMBDA,
        "budget": args.budget,
        "layer_id": args.layer_id,
        "model": MODEL_NAME,
        "epsilon": args.epsilon,
        "transitions_completed": [item.name for item in transitions],
        "transition_summaries": transition_summaries,
        "pooled_remove_jaccard_ci": bootstrap_mean_ci(
            [record["delta_q_jaccard"] for record in pooled_removals],
            args.seed,
        ),
        "pooled_remove_edit_ci": bootstrap_mean_ci(
            [record["delta_q_edit"] for record in pooled_removals],
            args.seed + 1,
        ),
        "pooled_add_jaccard_ci": bootstrap_mean_ci(
            [record["delta_q_jaccard"] for record in pooled_additions],
            args.seed + 2,
        ),
        "pooled_add_edit_ci": bootstrap_mean_ci(
            [record["delta_q_edit"] for record in pooled_additions],
            args.seed + 3,
        ),
        "pooled_remove_jaccard_correlations": predictor_correlations(
            pooled_removals,
            "delta_q_jaccard",
        ),
        "pooled_remove_edit_correlations": predictor_correlations(
            pooled_removals,
            "delta_q_edit",
        ),
        "pooled_add_jaccard_correlations": predictor_correlations(
            pooled_additions,
            "delta_q_jaccard",
        ),
        "pooled_add_edit_correlations": predictor_correlations(
            pooled_additions,
            "delta_q_edit",
        ),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output_dir / "summary.json", pooled_summary)
    for filename, records in (
        ("pooled_leave_one_out.jsonl", pooled_removals),
        ("pooled_add_one_in.jsonl", pooled_additions),
    ):
        with (output_dir / filename).open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
    write_pooled_report(output_dir, pooled_summary)
    print(f"Cross-transition causal map: {output_dir}")


if __name__ == "__main__":
    main()
