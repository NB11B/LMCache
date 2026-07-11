from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from causal_leverage_mapping import (
    MODEL_NAME,
    POLICY_LAMBDA,
    POLICY_NAME,
    error_mass,
    launch_worker,
    write_json,
)
from causal_swap_mapping import (
    choose_swap,
    rank_context,
    run_swap,
)
from cross_transition_causal_mapping import (
    TRANSITIONS,
    Transition,
    bootstrap_mean_ci,
    downstream_quality,
    intact_validity,
    structural_fields,
    target_graphlb_records,
    worker_args,
)


def load_marginal_deltas(evidence_dir: Path) -> dict[str, dict[tuple[str, int], float]]:
    values: dict[str, dict[tuple[str, int], float]] = {
        "remove_jaccard": {},
        "remove_edit": {},
        "add_jaccard": {},
        "add_edit": {},
    }
    sources = (
        ("remove", evidence_dir / "pooled_leave_one_out.jsonl"),
        ("add", evidence_dir / "pooled_add_one_in.jsonl"),
    )
    for operation, path in sources:
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                prefix = "remove" if operation == "remove" else "add"
                key = (record["transition_type"], int(record["block_index"]))
                values[f"{prefix}_jaccard"][key] = float(
                    record["delta_q_jaccard"]
                )
                values[f"{prefix}_edit"][key] = float(record["delta_q_edit"])
    return values


def selected_neighbor_count(index: int, selected: set[int]) -> int:
    return sum(neighbor in selected for neighbor in (index - 1, index + 1))


def pair_features(
    remove_node: dict[str, Any],
    add_node: dict[str, Any],
    selected: set[int],
) -> dict[str, Any]:
    remove_index = int(remove_node["block_index"])
    add_index = int(add_node["block_index"])
    remove_neighbors = {
        neighbor for neighbor in (remove_index - 1, remove_index + 1)
        if neighbor in selected
    }
    add_neighbors = {
        neighbor for neighbor in (add_index - 1, add_index + 1)
        if neighbor in selected
    }
    remove_boundary = float(remove_node["boundary_distance_tokens"] or 0.0)
    add_boundary = float(add_node["boundary_distance_tokens"] or 0.0)
    remove_start = int(remove_node["token_start"])
    add_start = int(add_node["token_start"])
    return {
        "block_distance": abs(remove_index - add_index),
        "token_start_distance": abs(remove_start - add_start),
        "same_chunk_proxy": remove_start // 32 == add_start // 32,
        "same_boundary_segment": (remove_boundary <= 8.0)
        == (add_boundary <= 8.0),
        "neighbor_overlap": len(remove_neighbors & add_neighbors),
        "remove_selected_neighbor_count": len(remove_neighbors),
        "add_selected_neighbor_count": len(add_neighbors),
        "residual_rank_gap": abs(
            float(remove_node["residual_rank"])
            - float(add_node["residual_rank"])
        ),
        "coherence_rank_gap": abs(
            float(remove_node["coherence_rank"])
            - float(add_node["coherence_rank"])
        ),
        "graphlb_score_gap": abs(
            float(remove_node["graphlb_score"])
            - float(add_node["graphlb_score"])
        ),
        "fills_vacated_role": abs(remove_index - add_index) <= 1,
    }


def choose_pairs(
    nodes: list[dict[str, Any]],
    selected: set[int],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    choices = choose_swap(nodes, selected, seed)
    remove_candidates = sorted(
        choices["causal"]["necessity_scores"],
        key=lambda index: (
            choices["causal"]["necessity_scores"][index],
            index,
        ),
    )[:2]
    add_candidates = sorted(
        choices["causal"]["opportunity_scores"],
        key=lambda index: (
            -choices["causal"]["opportunity_scores"][index],
            index,
        ),
    )[:3]
    pairs = [
        {
            "remove": remove_index,
            "add": add_index,
            "necessity_score": choices["causal"]["necessity_scores"][
                remove_index
            ],
            "opportunity_score": choices["causal"]["opportunity_scores"][
                add_index
            ],
        }
        for remove_index in remove_candidates
        for add_index in add_candidates
    ]
    return pairs, {
        "remove_candidates": remove_candidates,
        "add_candidates": add_candidates,
        "necessity_scores": choices["causal"]["necessity_scores"],
        "opportunity_scores": choices["causal"]["opportunity_scores"],
    }


def interaction_record(
    swap_record: dict[str, Any],
    transition: Transition,
    marginal: dict[str, dict[tuple[str, int], float]],
) -> dict[str, Any]:
    key_remove = (transition.name, int(swap_record["remove_block"]))
    key_add = (transition.name, int(swap_record["add_block"]))
    remove_jaccard = marginal["remove_jaccard"].get(key_remove)
    add_jaccard = marginal["add_jaccard"].get(key_add)
    remove_edit = marginal["remove_edit"].get(key_remove)
    add_edit = marginal["add_edit"].get(key_add)
    record = dict(swap_record)
    record.update(
        {
            "marginal_remove_delta_q_jaccard": remove_jaccard,
            "marginal_add_delta_q_jaccard": add_jaccard,
            "marginal_remove_delta_q_edit": remove_edit,
            "marginal_add_delta_q_edit": add_edit,
            "gamma_jaccard": (
                swap_record["delta_q_jaccard"] + remove_jaccard + add_jaccard
                if remove_jaccard is not None and add_jaccard is not None
                else None
            ),
            "gamma_edit": (
                swap_record["delta_q_edit"] + remove_edit + add_edit
                if remove_edit is not None and add_edit is not None
                else None
            ),
        }
    )
    return record


def fmt_ci(value: dict[str, Any]) -> str:
    if value["mean"] is None:
        return "n/a"
    return f"{value['mean']:.4f} [{value['ci_low']:.4f}, {value['ci_high']:.4f}]"


def write_report(
    path: Path,
    summaries: list[dict[str, Any]],
    pooled: dict[str, Any],
) -> None:
    lines = [
        "# GraphLB pairwise interaction map",
        "",
        "This experiment preserves the frozen graphlb_residual_boundary_v1 selector and B=0.20 budget.",
        "For each valid transition, it tests the 2 lowest-necessity selected blocks against the 3 highest-opportunity omitted blocks.",
        "",
        "| Transition | Pairs | Mean swap dJ | Mean swap dE | Mean Gamma J | Mean Gamma E |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        records = summary["pair_records"]
        lines.append(
            "| {name} | {count} | {dj:+.4f} | {de:+.4f} | {gj} | {ge} |".format(
                name=summary["transition_type"],
                count=len(records),
                dj=sum(r["delta_q_jaccard"] for r in records) / len(records)
                if records
                else 0.0,
                de=sum(r["delta_q_edit"] for r in records) / len(records)
                if records
                else 0.0,
                gj=(
                    f"{sum(r['gamma_jaccard'] for r in records if r['gamma_jaccard'] is not None) / sum(r['gamma_jaccard'] is not None for r in records):+.4f}"
                    if any(r["gamma_jaccard"] is not None for r in records)
                    else "n/a"
                ),
                ge=(
                    f"{sum(r['gamma_edit'] for r in records if r['gamma_edit'] is not None) / sum(r['gamma_edit'] is not None for r in records):+.4f}"
                    if any(r["gamma_edit"] is not None for r in records)
                    else "n/a"
                ),
            )
        )
    lines.extend(
        [
            "",
            "## Pooled bootstrap mean CI",
            "",
            "| Measure | Mean [95% CI] |",
            "|---|---:|",
            f"| Swap Jaccard delta | {fmt_ci(pooled['swap_jaccard_ci'])} |",
            f"| Swap edit delta | {fmt_ci(pooled['swap_edit_ci'])} |",
            f"| Gamma Jaccard | {fmt_ci(pooled['gamma_jaccard_ci'])} |",
            f"| Gamma edit | {fmt_ci(pooled['gamma_edit_ci'])} |",
            "",
            f"Completed pairs: {pooled['pair_count']}",
            f"Transitions with complete marginal decomposition: {pooled['complete_gamma_count']}",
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
    transitions = (
        list(TRANSITIONS)
        if args.transitions == "all"
        else [transition_by_name[name.strip()] for name in args.transitions.split(",")]
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = (
        args.output_dir
        or Path("outputs/graphlb_cacheblend/causal_interaction_v1") / stamp
    ).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    evidence_dir = Path(__file__).resolve().parents[1] / "evidence" / "causal_cross_transition_full_v1"
    marginal = load_marginal_deltas(evidence_dir)
    all_records: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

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
                run_dir, transition.target_label, args.layer_id
            )
            intact_results.append(result)
            intact_requests.append(request)
            intact_nodes.append(nodes)
        if len({result["output_token_ids_sha256"] for result in intact_results}) != 1:
            raise RuntimeError(f"Non-deterministic intact baseline: {transition.name}")
        intact = intact_results[0]
        request = intact_requests[0]
        nodes = intact_nodes[0]
        selected = set(request["frozen_selected_block_indices"])
        intact_quality = downstream_quality(intact, teacher)
        validity = intact_validity(intact_quality, teacher, args.epsilon)
        summary: dict[str, Any] = {
            "transition_type": transition.name,
            "baseline_validity": validity,
            "intact_quality": intact_quality,
            "selected_count": len(selected),
            "pair_records": [],
        }
        if validity["category"] == "valid_causal_baseline":
            pairs, score_context = choose_pairs(nodes, selected, args.seed)
            summary["pair_selection"] = score_context
            rank_info = rank_context(nodes, selected)
            addition_records = []
            for add_index in sorted({pair["add"] for pair in pairs}):
                addition_dir = directory / f"add_candidate_{add_index:03d}"
                addition = launch_worker(
                    worker,
                    "addition",
                    addition_dir,
                    intervention_operation="add",
                    intervened_block=add_index,
                )
                addition_request, _ = target_graphlb_records(
                    addition_dir, transition.target_label, args.layer_id
                )
                actual_addition = set(
                    addition_request["actual_selected_block_indices"]
                )
                expected_addition = selected | {add_index}
                if actual_addition != expected_addition:
                    raise RuntimeError(
                        f"Addition changed unexpected blocks for {transition.name}: "
                        f"expected={sorted(expected_addition)} actual={sorted(actual_addition)}"
                    )
                addition_quality = downstream_quality(addition, teacher)
                marginal["add_jaccard"][(transition.name, add_index)] = (
                    addition_quality["jaccard"] - intact_quality["jaccard"]
                )
                marginal["add_edit"][(transition.name, add_index)] = (
                    addition_quality["normalized_edit_similarity"]
                    - intact_quality["normalized_edit_similarity"]
                )
                addition_records.append(
                    {
                        "block_index": add_index,
                        "delta_q_jaccard": marginal["add_jaccard"][
                            (transition.name, add_index)
                        ],
                        "delta_q_edit": marginal["add_edit"][
                            (transition.name, add_index)
                        ],
                        "quality": addition_quality,
                    }
                )
            summary["add_one_records"] = addition_records
            for pair_number, pair in enumerate(pairs, start=1):
                remove_node = next(
                    node for node in nodes if int(node["block_index"]) == pair["remove"]
                )
                add_node = next(
                    node for node in nodes if int(node["block_index"]) == pair["add"]
                )
                swap = run_swap(
                    worker,
                    transition,
                    directory / f"pair_{pair_number:02d}",
                    "interaction_pair",
                    pair["remove"],
                    pair["add"],
                    selected,
                    nodes,
                    teacher,
                    intact_quality,
                    error_mass(nodes, selected),
                    rank_info,
                )
                swap["pair_number"] = pair_number
                swap["necessity_score"] = pair["necessity_score"]
                swap["opportunity_score"] = pair["opportunity_score"]
                swap["pair_features"] = pair_features(remove_node, add_node, selected)
                swap["remove_structural"] = structural_fields(remove_node)
                swap["add_structural"] = structural_fields(add_node)
                record = interaction_record(swap, transition, marginal)
                summary["pair_records"].append(record)
                all_records.append(record)
        write_json(directory / "summary.json", summary)
        summaries.append(summary)

    gamma_jaccard = [
        record["gamma_jaccard"]
        for record in all_records
        if record["gamma_jaccard"] is not None
    ]
    gamma_edit = [
        record["gamma_edit"]
        for record in all_records
        if record["gamma_edit"] is not None
    ]
    pooled = {
        "policy": POLICY_NAME,
        "lambda": POLICY_LAMBDA,
        "budget": args.budget,
        "model": MODEL_NAME,
        "transitions_completed": [transition.name for transition in transitions],
        "pair_count": len(all_records),
        "complete_gamma_count": len(gamma_edit),
        "swap_jaccard_ci": bootstrap_mean_ci(
            [record["delta_q_jaccard"] for record in all_records], args.seed
        ),
        "swap_edit_ci": bootstrap_mean_ci(
            [record["delta_q_edit"] for record in all_records], args.seed + 1
        ),
        "gamma_jaccard_ci": bootstrap_mean_ci(gamma_jaccard, args.seed + 2),
        "gamma_edit_ci": bootstrap_mean_ci(gamma_edit, args.seed + 3),
        "transition_summaries": summaries,
    }
    write_json(output_dir / "summary.json", pooled)
    with (output_dir / "interaction_records.jsonl").open("w", encoding="utf-8") as stream:
        for record in all_records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    write_report(output_dir / "interaction_report.md", summaries, pooled)
    print(f"Causal interaction map: {output_dir}")


if __name__ == "__main__":
    main()
