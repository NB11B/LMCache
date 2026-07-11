from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from causal_leverage_mapping import target_graphlb_records
from cross_transition_causal_mapping import TRANSITIONS


def components(selected: set[int]) -> int:
    if not selected:
        return 0
    ordered = sorted(selected)
    return 1 + sum(right != left + 1 for left, right in zip(ordered, ordered[1:]))


def max_gap(selected: set[int]) -> int:
    ordered = sorted(selected)
    if len(ordered) < 2:
        return 0
    return max(right - left - 1 for left, right in zip(ordered, ordered[1:]))


def neighbor_support(selected: set[int]) -> float:
    if not selected:
        return 0.0
    internal_edges = sum(index + 1 in selected for index in selected)
    return 2.0 * internal_edges / len(selected)


def laplacian_energy(selected: set[int], node_count: int) -> int:
    return sum(
        ((index in selected) != (index + 1 in selected))
        for index in range(max(node_count - 1, 0))
    )


def rank_values(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        while end < len(ordered) and ordered[end][1] == ordered[cursor][1]:
            end += 1
        rank = (cursor + end - 1) / 2.0 + 1.0
        for position in range(cursor, end):
            ranks[ordered[position][0]] = rank
        cursor = end
    return ranks


def pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) < 3 or len(left) != len(right):
        return None
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right))
    left_norm = math.sqrt(sum((a - left_mean) ** 2 for a in left))
    right_norm = math.sqrt(sum((b - right_mean) ** 2 for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return None
    return numerator / (left_norm * right_norm)


def spearman(records: list[dict[str, Any]], key: str, target: str) -> float | None:
    usable = [record for record in records if record.get(key) is not None]
    if len(usable) < 3:
        return None
    return pearson(
        rank_values([float(record[key]) for record in usable]),
        rank_values([float(record[target]) for record in usable]),
    )


def structural_state(
    selected: set[int],
    nodes: list[dict[str, Any]],
) -> dict[str, float]:
    boundary = {
        int(node["block_index"])
        for node in nodes
        if float(node.get("boundary_distance_tokens") or 0.0) <= 8.0
    }
    return {
        "components": float(components(selected)),
        "boundary_coverage": len(selected & boundary) / max(len(selected), 1),
        "max_gap": float(max_gap(selected)),
        "neighbor_support": neighbor_support(selected),
        "laplacian_energy": float(laplacian_energy(selected, len(nodes))),
    }


def enrich_records(
    records: list[dict[str, Any]],
    run_root: Path,
) -> list[dict[str, Any]]:
    transitions = {transition.name: transition for transition in TRANSITIONS}
    cached_state: dict[str, tuple[set[int], list[dict[str, Any]]]] = {}
    enriched = []
    for record in records:
        transition = transitions[record["transition_type"]]
        if transition.name not in cached_state:
            request, nodes = target_graphlb_records(
                run_root / transition.name / "intact_01",
                transition.target_label,
                1,
            )
            cached_state[transition.name] = (
                set(request["frozen_selected_block_indices"]),
                nodes,
            )
        selected, nodes = cached_state[transition.name]
        remove_index = int(record["remove_block"])
        add_index = int(record["add_block"])
        after = (selected - {remove_index}) | {add_index}
        before_state = structural_state(selected, nodes)
        after_state = structural_state(after, nodes)
        node_by_index = {int(node["block_index"]): node for node in nodes}
        remove_neighbors = {
            index
            for index in (remove_index - 1, remove_index + 1)
            if index in selected
        }
        add_neighbors = {
            index
            for index in (add_index - 1, add_index + 1)
            if index in selected
        }
        union = len(remove_neighbors | add_neighbors)
        enriched_record = dict(record)
        enriched_record.update(
            {
                "topology_before": before_state,
                "topology_after": after_state,
                "delta_components": after_state["components"]
                - before_state["components"],
                "delta_boundary_coverage": after_state["boundary_coverage"]
                - before_state["boundary_coverage"],
                "delta_max_gap": after_state["max_gap"] - before_state["max_gap"],
                "delta_neighbor_support": after_state["neighbor_support"]
                - before_state["neighbor_support"],
                "delta_laplacian_energy": after_state["laplacian_energy"]
                - before_state["laplacian_energy"],
                "graph_distance": abs(remove_index - add_index),
                "token_distance": abs(
                    int(node_by_index[remove_index]["token_start"])
                    - int(node_by_index[add_index]["token_start"])
                ),
                "neighborhood_similarity": (
                    len(remove_neighbors & add_neighbors) / union if union else 1.0
                ),
                "selected_neighbor_count_difference": abs(
                    len(remove_neighbors) - len(add_neighbors)
                ),
                "residual_difference": abs(
                    float(node_by_index[remove_index]["residual_rank"])
                    - float(node_by_index[add_index]["residual_rank"])
                ),
                "coherence_difference": abs(
                    float(node_by_index[remove_index]["coherence_rank"])
                    - float(node_by_index[add_index]["coherence_rank"])
                ),
                "pressure_difference": abs(
                    float(node_by_index[remove_index]["pressure_score"])
                    - float(node_by_index[add_index]["pressure_score"])
                ),
            }
        )
        enriched.append(enriched_record)
    return enriched


def write_report(path: Path, records: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    lines = [
        "# GraphLB causal topology analysis",
        "",
        "Retrospective analysis of the 30 completed pairwise swaps. No new model runs were launched.",
        "",
        "## Spearman correlation with Gamma",
        "",
        "| Feature | Gamma Jaccard | Gamma edit |",
        "|---|---:|---:|",
    ]
    for feature in summary["features"]:
        lines.append(
            f"| {feature} | {summary['correlations_jaccard'][feature]} | {summary['correlations_edit'][feature]} |"
        )
    lines.extend(
        [
            "",
            "## Transition means",
            "",
            "| Transition | Pairs | Mean Gamma J | Mean Gamma E | Mean d components | Mean d max gap | Mean d Laplacian |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for transition, values in summary["transition_means"].items():
        lines.append(
            f"| {transition} | {values['count']} | {values['gamma_jaccard']:+.4f} | {values['gamma_edit']:+.4f} | {values['delta_components']:+.4f} | {values['delta_max_gap']:+.4f} | {values['delta_laplacian_energy']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Extreme interactions",
            "",
            "| Kind | Transition | Remove | Add | Gamma edit | Graph distance | d components | d max gap | d Laplacian |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label, record in (("Most beneficial", summary["best"]), ("Most harmful", summary["worst"])):
        lines.append(
            f"| {label} | {record['transition_type']} | {record['remove_block']} | {record['add_block']} | {record['gamma_edit']:+.4f} | {record['graph_distance']} | {record['delta_components']:+.0f} | {record['delta_max_gap']:+.0f} | {record['delta_laplacian_energy']:+.0f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--records",
        type=Path,
        default=Path("experiments/graphlb_cacheblend/evidence/causal_interaction_v1/interaction_records.jsonl"),
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("outputs/graphlb_cacheblend/causal_interaction_v1/20260711T061840Z"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/graphlb_cacheblend/evidence/causal_topology_v1"),
    )
    args = parser.parse_args()
    records = [
        json.loads(line)
        for line in args.records.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    enriched = enrich_records(records, args.run_root)
    features = [
        "graph_distance",
        "token_distance",
        "neighborhood_similarity",
        "selected_neighbor_count_difference",
        "delta_components",
        "delta_boundary_coverage",
        "delta_max_gap",
        "delta_neighbor_support",
        "delta_laplacian_energy",
        "residual_difference",
        "coherence_difference",
        "pressure_difference",
    ]
    correlations_jaccard = {
        feature: spearman(enriched, feature, "gamma_jaccard") for feature in features
    }
    correlations_edit = {
        feature: spearman(enriched, feature, "gamma_edit") for feature in features
    }
    transition_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in enriched:
        transition_groups[record["transition_type"]].append(record)
    transition_means = {}
    for transition, group in transition_groups.items():
        transition_means[transition] = {
            "count": len(group),
            "gamma_jaccard": sum(r["gamma_jaccard"] for r in group) / len(group),
            "gamma_edit": sum(r["gamma_edit"] for r in group) / len(group),
            "delta_components": sum(r["delta_components"] for r in group) / len(group),
            "delta_max_gap": sum(r["delta_max_gap"] for r in group) / len(group),
            "delta_laplacian_energy": sum(
                r["delta_laplacian_energy"] for r in group
            )
            / len(group),
        }
    summary = {
        "record_count": len(enriched),
        "features": features,
        "correlations_jaccard": correlations_jaccard,
        "correlations_edit": correlations_edit,
        "transition_means": transition_means,
        "best": max(enriched, key=lambda record: record["gamma_edit"]),
        "worst": min(enriched, key=lambda record: record["gamma_edit"]),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "topology_records.jsonl").write_text(
        "\n".join(json.dumps(record, sort_keys=True) for record in enriched) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_report(args.output_dir / "topology_report.md", enriched, summary)
    print(f"Topology analysis: {args.output_dir}")


if __name__ == "__main__":
    main()
