from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from causal_leverage_mapping import (
    MODEL_NAME,
    POLICY_LAMBDA,
    POLICY_NAME,
    error_mass,
    launch_worker,
    quality_metrics,
    read_jsonl,
    target_graphlb_records,
    write_json,
)
from cross_transition_causal_mapping import (
    TRANSITIONS,
    Transition,
    bootstrap_mean_ci,
    downstream_quality,
    intact_validity,
    predictor_correlations,
    structural_fields,
    worker_args,
)


def percentile(values: list[float]) -> dict[int, float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    denominator = max(len(values) - 1, 1)
    return {
        index: rank / denominator for rank, index in enumerate(order)
    }


def choose_swap(
    nodes: list[dict[str, Any]],
    selected: set[int],
    seed: int,
) -> dict[str, Any]:
    indices = [int(node["block_index"]) for node in nodes]
    by_index = {int(node["block_index"]): node for node in nodes}

    error_rank = percentile([float(node["block_error"]) for node in nodes])
    coherence_rank = percentile(
        [float(node["coherence_rank"]) for node in nodes]
    )
    pressure_rank = percentile(
        [float(node["pressure_score"]) for node in nodes]
    )
    recursive_rank = percentile(
        [float(node["recursive_pressure"]) for node in nodes]
    )
    entropy_rank = percentile([float(node["entropy"]) for node in nodes])
    curvature_rank = percentile(
        [float(node["curvature"]) for node in nodes]
    )
    distances = [
        float(node["boundary_distance_tokens"])
        if node["boundary_distance_tokens"] is not None
        else float(max(int(other["token_end"]) for other in nodes))
        for node in nodes
    ]
    distance_rank = percentile(distances)
    proximity_rank = {
        index: 1.0 - distance_rank[index] for index in indices
    }

    necessity = {
        index: (
            0.50 * error_rank[index]
            + 0.30 * coherence_rank[index]
            + 0.20 * proximity_rank[index]
        )
        for index in selected
    }
    omitted = set(indices) - selected
    opportunity = {
        index: (
            0.40 * pressure_rank[index]
            + 0.30 * recursive_rank[index]
            + 0.15 * entropy_rank[index]
            + 0.10 * curvature_rank[index]
            + 0.05 * distance_rank[index]
        )
        for index in omitted
    }
    causal_remove = min(necessity, key=necessity.get)
    causal_add = max(opportunity, key=opportunity.get)

    rng = random.Random(seed)
    random_remove = rng.choice(sorted(selected))
    random_add = rng.choice(sorted(omitted))

    return {
        "causal": {
            "remove": causal_remove,
            "add": causal_add,
            "necessity_scores": necessity,
            "opportunity_scores": opportunity,
        },
        "random": {"remove": random_remove, "add": random_add},
        "by_index": by_index,
    }


def run_swap(
    worker: SimpleNamespace,
    transition: Transition,
    output_dir: Path,
    arm: str,
    remove_index: int,
    add_index: int,
    selected: set[int],
    nodes: list[dict[str, Any]],
    teacher: dict[str, Any],
    intact_quality: dict[str, Any],
    intact_error_mass: float,
    rank_context: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    result = launch_worker(
        worker,
        "swap",
        output_dir,
        intervention_operation="swap",
        intervened_block=remove_index,
        swap_remove=remove_index,
        swap_add=add_index,
    )
    request, _ = target_graphlb_records(
        output_dir,
        transition.target_label,
        worker.layer_id,
    )
    actual = set(request["actual_selected_block_indices"])
    expected = (selected - {remove_index}) | {add_index}
    if actual != expected or len(actual) != len(selected):
        raise RuntimeError(
            f"{arm} swap changed selection cardinality or membership"
        )
    quality = downstream_quality(result, teacher)
    record = {
        "transition_type": transition.name,
        "arm": arm,
        "remove_block": remove_index,
        "add_block": add_index,
        "delta_q_jaccard": quality["jaccard"] - intact_quality["jaccard"],
        "delta_q_edit": quality["normalized_edit_similarity"]
        - intact_quality["normalized_edit_similarity"],
        "intact_quality": intact_quality,
        "swap_quality": quality,
        "intact_error_mass": intact_error_mass,
        "swap_error_mass": error_mass(nodes, actual),
        "selected_count": len(selected),
        "remove_structural": structural_fields(
            next(node for node in nodes if int(node["block_index"]) == remove_index)
        ),
        "add_structural": structural_fields(
            next(node for node in nodes if int(node["block_index"]) == add_index)
        ),
        "remove_rank_context": rank_context[remove_index],
        "add_rank_context": rank_context[add_index],
        "remove_output_hash": result["output_token_ids_sha256"],
    }
    return record


def rank_context(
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
    return {
        int(node["block_index"]): {
            "graphlb_rank": rank,
            "distance_below_cutoff": cutoff - float(node["graphlb_score"]),
        }
        for rank, node in enumerate(ordered, start=1)
    }


def _fmt_ci(value: dict[str, Any]) -> str:
    mean = value.get("mean")
    low = value.get("ci_low")
    high = value.get("ci_high")
    if mean is None:
        return "n/a"
    return f"{mean:.4f} [{low:.4f}, {high:.4f}]"


def write_swap_report(
    path: Path,
    transition_summaries: list[dict[str, Any]],
    pooled_summary: dict[str, Any],
) -> None:
    lines = [
        "# GraphLB causal swap report",
        "",
        "Budget-neutral swaps keep the frozen selector and B=0.20 budget fixed.",
        "The intact arm is the no-swap control; random and causal arms each replace one selected block with one omitted block.",
        "",
        "| Transition | Baseline | Intact Jaccard | Intact edit | Random dJ | Random dE | Causal dJ | Causal dE |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in transition_summaries:
        quality = summary["intact_quality"]
        records = {record["arm"]: record for record in summary["swap_records"]}
        random_record = records.get("random")
        causal_record = records.get("causal")
        def metric(record: dict[str, Any] | None, key: str) -> str:
            return "n/a" if record is None else f"{record[key]:+.4f}"
        lines.append(
            "| {transition} | {category} | {jaccard:.4f} | {edit:.4f} | {random_j} | {random_e} | {causal_j} | {causal_e} |".format(
                transition=summary["transition_type"],
                category=summary["intact_validity"]["category"],
                jaccard=quality["jaccard"],
                edit=quality["normalized_edit_similarity"],
                random_j=metric(random_record, "delta_q_jaccard"),
                random_e=metric(random_record, "delta_q_edit"),
                causal_j=metric(causal_record, "delta_q_jaccard"),
                causal_e=metric(causal_record, "delta_q_edit"),
            )
        )
    lines.extend(
        [
            "",
            "## Pooled bootstrap mean CI",
            "",
            "| Arm | Jaccard delta | Edit similarity delta |",
            "|---|---:|---:|",
            f"| Random | {_fmt_ci(pooled_summary['random_delta_q_jaccard_ci'])} | {_fmt_ci(pooled_summary['random_delta_q_edit_ci'])} |",
            f"| Causal | {_fmt_ci(pooled_summary['causal_delta_q_jaccard_ci'])} | {_fmt_ci(pooled_summary['causal_delta_q_edit_ci'])} |",
            "",
            f"Transitions completed: {', '.join(pooled_summary['transitions_completed'])}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--transitions", default="all")
    parser.add_argument("--budget", type=float, default=0.20)
    parser.add_argument("--layer-id", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--seed", type=int, default=173)
    parser.add_argument("--intact-repeats", type=int, default=2)
    parser.add_argument("--epsilon", type=float, default=1e-6)
    args = parser.parse_args()

    transition_by_name = {item.name: item for item in TRANSITIONS}
    if args.transitions == "all":
        transitions = list(TRANSITIONS)
    else:
        names = [name.strip() for name in args.transitions.split(",")]
        transitions = [transition_by_name[name] for name in names]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = (
        args.output_dir
        or Path("outputs/graphlb_cacheblend/causal_swap_v1") / stamp
    ).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)

    all_records = []
    transition_summaries = []
    for transition in transitions:
        directory = output_dir / transition.name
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
        if len({result["output_token_ids_sha256"] for result in intact_results}) != 1:
            raise RuntimeError("Intact swap baseline is not deterministic")

        intact = intact_results[0]
        request = intact_requests[0]
        nodes = intact_nodes[0]
        selected = set(request["frozen_selected_block_indices"])
        intact_quality = downstream_quality(intact, teacher)
        validity = intact_validity(intact_quality, teacher, args.epsilon)
        rank_info = rank_context(nodes, selected)
        choices = choose_swap(nodes, selected, args.seed)
        records = []
        if validity["category"] == "valid_causal_baseline":
            for arm in ("random", "causal"):
                choice = choices[arm]
                record = run_swap(
                    worker,
                    transition,
                    directory / arm,
                    arm,
                    choice["remove"],
                    choice["add"],
                    selected,
                    nodes,
                    teacher,
                    intact_quality,
                    error_mass(nodes, selected),
                    rank_info,
                )
                if arm == "causal":
                    record["necessity_scores"] = choices["causal"][
                        "necessity_scores"
                    ]
                    record["opportunity_scores"] = choices["causal"][
                        "opportunity_scores"
                    ]
                    record["causal_necessity_score"] = choices["causal"][
                        "necessity_scores"
                    ][choice["remove"]]
                    record["causal_opportunity_score"] = choices["causal"][
                        "opportunity_scores"
                    ][choice["add"]]
                records.append(record)
                all_records.append(record)
        summary = {
            "transition_type": transition.name,
            "policy": POLICY_NAME,
            "lambda": POLICY_LAMBDA,
            "budget": args.budget,
            "model": MODEL_NAME,
            "selected_count": len(selected),
            "intact_quality": intact_quality,
            "intact_validity": validity,
            "arms_tested": [record["arm"] for record in records],
            "swap_records": records,
        }
        write_json(directory / "summary.json", summary)
        transition_summaries.append(summary)

    pooled_summary = {
        "policy": POLICY_NAME,
        "lambda": POLICY_LAMBDA,
        "budget": args.budget,
        "transitions_completed": [item.name for item in transitions],
        "transition_summaries": transition_summaries,
        "random_delta_q_jaccard_ci": bootstrap_mean_ci(
            [record["delta_q_jaccard"] for record in all_records if record["arm"] == "random"],
            args.seed,
        ),
        "random_delta_q_edit_ci": bootstrap_mean_ci(
            [record["delta_q_edit"] for record in all_records if record["arm"] == "random"],
            args.seed + 1,
        ),
        "causal_delta_q_jaccard_ci": bootstrap_mean_ci(
            [record["delta_q_jaccard"] for record in all_records if record["arm"] == "causal"],
            args.seed + 2,
        ),
        "causal_delta_q_edit_ci": bootstrap_mean_ci(
            [record["delta_q_edit"] for record in all_records if record["arm"] == "causal"],
            args.seed + 3,
        ),
    }
    write_json(output_dir / "summary.json", pooled_summary)
    with (output_dir / "swap_records.jsonl").open("w", encoding="utf-8") as stream:
        for record in all_records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    write_swap_report(output_dir / "swap_report.md", transition_summaries, pooled_summary)
    print(f"Causal swap map: {output_dir}")


if __name__ == "__main__":
    main()
