from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from causal_interaction_mapping import choose_pairs
from causal_leverage_mapping import (
    MODEL_NAME,
    POLICY_LAMBDA,
    POLICY_NAME,
    error_mass,
    launch_worker,
    target_graphlb_records,
    write_json,
)
from causal_swap_mapping import choose_swap, rank_context, run_swap
from causal_topology_analysis import structural_state
from cross_transition_causal_mapping import (
    TRANSITIONS,
    Transition,
    bootstrap_mean_ci,
    downstream_quality,
    intact_validity,
    worker_args,
)


REGIME_BY_TRANSITION = {
    "reordered": "fragile",
    "deleted": "fragile",
    "inserted": "reconfigurable",
    "multiple_simultaneous_edits": "reconfigurable",
    "contradictory_insertion": "degenerate_recovery",
    "semantic_replacement": "degenerate_recovery",
    "return_to_prior": "degenerate_recovery",
}


def quality_delta(quality: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float]:
    return {
        "delta_q_jaccard": quality["jaccard"] - baseline["jaccard"],
        "delta_q_edit": quality["normalized_edit_similarity"]
        - baseline["normalized_edit_similarity"],
    }


def topology_candidate(
    pairs: list[dict[str, Any]],
    nodes: list[dict[str, Any]],
    selected: set[int],
) -> dict[str, Any]:
    node_by_index = {int(node["block_index"]): node for node in nodes}
    before = structural_state(selected, nodes)
    scored = []
    for pair in pairs:
        after_selected = (selected - {pair["remove"]}) | {pair["add"]}
        after = structural_state(after_selected, nodes)
        key = (
            abs(after["components"] - before["components"]),
            abs(after["laplacian_energy"] - before["laplacian_energy"]),
            abs(after["neighbor_support"] - before["neighbor_support"]),
            abs(after["max_gap"] - before["max_gap"]),
            abs(pair["remove"] - pair["add"]),
            -pair["opportunity_score"],
        )
        scored.append(
            {
                **pair,
                "topology_key": list(key),
                "topology_before": before,
                "topology_after": after,
                "remove_structural": node_by_index[pair["remove"]],
                "add_structural": node_by_index[pair["add"]],
            }
        )
    return min(scored, key=lambda candidate: candidate["topology_key"])


def run_add_recovery(
    worker: Any,
    transition: Transition,
    output_dir: Path,
    add_index: int,
    selected: set[int],
    teacher: dict[str, Any],
    intact_quality: dict[str, Any],
    layer_id: int,
) -> dict[str, Any]:
    result = launch_worker(
        worker,
        "addition",
        output_dir,
        intervention_operation="add",
        intervened_block=add_index,
    )
    request, _ = target_graphlb_records(
        output_dir, transition.target_label, layer_id
    )
    actual = set(request["actual_selected_block_indices"])
    expected = selected | {add_index}
    if actual != expected:
        raise RuntimeError(
            f"Recovery addition changed unexpected blocks: "
            f"expected={sorted(expected)} actual={sorted(actual)}"
        )
    quality = downstream_quality(result, teacher)
    return {
        "action": "add_recovery",
        "add_block": add_index,
        "quality": quality,
        **quality_delta(quality, intact_quality),
        "output_hash": result["output_token_ids_sha256"],
    }


def write_report(path: Path, summaries: list[dict[str, Any]], pooled: dict[str, Any]) -> None:
    lines = [
        "# Regime-gated action test",
        "",
        "Policy A freezes the set. Policy B applies the prior ungated causal swap. Policy C gates action by transition regime and uses a topology-only candidate rule.",
        "",
        "| Transition | Regime | Baseline edit | Ungated dE | Gated action | Gated dE |",
        "|---|---|---:|---:|---|---:|",
    ]
    for summary in summaries:
        ungated = summary.get("ungated")
        gated = summary["gated"]
        ungated_delta = (
            "n/a" if ungated is None else f"{ungated['delta_q_edit']:+.4f}"
        )
        lines.append(
            f"| {summary['transition_type']} | {summary['regime']} | {summary['freeze']['quality']['normalized_edit_similarity']:.4f} | {ungated_delta} | {gated['action']} | {gated.get('delta_q_edit', 0.0):+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Pooled deltas vs freeze",
            "",
            "| Policy | Jaccard delta mean [95% CI] | Edit delta mean [95% CI] |",
            "|---|---:|---:|",
            f"| Ungated causal | {fmt_ci(pooled['ungated_jaccard_ci'])} | {fmt_ci(pooled['ungated_edit_ci'])} |",
            f"| Regime-gated | {fmt_ci(pooled['gated_jaccard_ci'])} | {fmt_ci(pooled['gated_edit_ci'])} |",
            "",
            "The gated policy is an experiment, not a deployment rule. Candidate selection uses topology features only and does not use measured output quality.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt_ci(value: dict[str, Any]) -> str:
    if value["mean"] is None:
        return "n/a"
    return f"{value['mean']:+.4f} [{value['ci_low']:+.4f}, {value['ci_high']:+.4f}]"


def finalize_existing(root: Path, seed: int = 173) -> None:
    summaries = []
    for transition in TRANSITIONS:
        summary_path = root / transition.name / "summary.json"
        summaries.append(json.loads(summary_path.read_text(encoding="utf-8")))
    ungated_records = [
        summary["ungated"]
        for summary in summaries
        if summary.get("ungated") is not None
    ]
    gated_records = [
        summary["gated"]
        for summary in summaries
        if summary["gated"]["action"] != "freeze"
    ]
    pooled = {
        "policy": POLICY_NAME,
        "lambda": POLICY_LAMBDA,
        "budget": 0.20,
        "model": MODEL_NAME,
        "transitions_completed": [item.name for item in TRANSITIONS],
        "ungated_jaccard_ci": bootstrap_mean_ci(
            [record["delta_q_jaccard"] for record in ungated_records], seed
        ),
        "ungated_edit_ci": bootstrap_mean_ci(
            [record["delta_q_edit"] for record in ungated_records], seed + 1
        ),
        "gated_jaccard_ci": bootstrap_mean_ci(
            [record["delta_q_jaccard"] for record in gated_records], seed + 2
        ),
        "gated_edit_ci": bootstrap_mean_ci(
            [record["delta_q_edit"] for record in gated_records], seed + 3
        ),
        "transition_summaries": summaries,
        "topology_rule": [
            "abs delta components",
            "abs delta Laplacian energy",
            "abs delta neighbor support",
            "abs delta max gap",
            "graph distance",
            "negative opportunity score tie-break",
        ],
        "interpretation_only": True,
        "finalized_without_new_model_runs": True,
    }
    write_json(root / "summary.json", pooled)
    with (root / "action_records.jsonl").open("w", encoding="utf-8") as stream:
        for summary in summaries:
            stream.write(json.dumps(summary, sort_keys=True) + "\n")
    write_report(root / "action_report.md", summaries, pooled)
    print(f"Finalized existing regime-gated action test: {root}")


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
    parser.add_argument("--finalize-root", type=Path)
    args = parser.parse_args()
    if args.finalize_root is not None:
        finalize_existing(args.finalize_root.resolve(), args.seed)
        return
    transition_by_name = {item.name: item for item in TRANSITIONS}
    transitions = (
        list(TRANSITIONS)
        if args.transitions == "all"
        else [transition_by_name[name.strip()] for name in args.transitions.split(",")]
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = (
        args.output_dir
        or Path("outputs/graphlb_cacheblend/regime_gated_action_v1") / stamp
    ).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    summaries = []
    ungated_records = []
    gated_records = []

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
            raise RuntimeError(f"Non-deterministic freeze baseline: {transition.name}")
        intact = intact_results[0]
        request = intact_requests[0]
        nodes = intact_nodes[0]
        selected = set(request["frozen_selected_block_indices"])
        intact_quality = downstream_quality(intact, teacher)
        validity = intact_validity(intact_quality, teacher, args.epsilon)
        regime = REGIME_BY_TRANSITION[transition.name]
        choices = choose_swap(nodes, selected, args.seed)
        rank_info = rank_context(nodes, selected)
        summary = {
            "transition_type": transition.name,
            "regime": regime,
            "baseline_validity": validity,
            "freeze": {"action": "freeze", "quality": intact_quality},
            "ungated": None,
            "gated": {"action": "freeze", "quality": intact_quality},
        }

        if validity["category"] != "degenerate_baseline":
            causal = choices["causal"]
            ungated = run_swap(
                worker,
                transition,
                directory / "ungated_causal",
                "ungated_causal",
                causal["remove"],
                causal["add"],
                selected,
                nodes,
                teacher,
                intact_quality,
                error_mass(nodes, selected),
                rank_info,
            )
            summary["ungated"] = ungated
            ungated_records.append(ungated)

        if regime == "fragile":
            summary["gated"] = {
                "action": "freeze",
                "quality": intact_quality,
                "delta_q_jaccard": 0.0,
                "delta_q_edit": 0.0,
            }
        elif regime == "reconfigurable":
            pairs, _ = choose_pairs(nodes, selected, args.seed)
            candidate = topology_candidate(pairs, nodes, selected)
            gated = run_swap(
                worker,
                transition,
                directory / "gated_topology_swap",
                "gated_topology_swap",
                candidate["remove"],
                candidate["add"],
                selected,
                nodes,
                teacher,
                intact_quality,
                error_mass(nodes, selected),
                rank_info,
            )
            gated["action"] = "topology_swap"
            gated["candidate"] = candidate
            summary["gated"] = gated
            gated_records.append(gated)
        else:
            add_index = max(
                choices["causal"]["opportunity_scores"],
                key=choices["causal"]["opportunity_scores"].get,
            )
            gated = run_add_recovery(
                worker,
                transition,
                directory / "gated_add_recovery",
                add_index,
                selected,
                teacher,
                intact_quality,
                args.layer_id,
            )
            gated["candidate_opportunity_score"] = choices["causal"][
                "opportunity_scores"
            ][add_index]
            summary["gated"] = gated
            gated_records.append(gated)
        write_json(directory / "summary.json", summary)
        summaries.append(summary)

    pooled = {
        "policy": POLICY_NAME,
        "lambda": POLICY_LAMBDA,
        "budget": args.budget,
        "model": MODEL_NAME,
        "transitions_completed": [item.name for item in transitions],
        "ungated_jaccard_ci": bootstrap_mean_ci(
            [record["delta_q_jaccard"] for record in ungated_records], args.seed
        ),
        "ungated_edit_ci": bootstrap_mean_ci(
            [record["delta_q_edit"] for record in ungated_records], args.seed + 1
        ),
        "gated_jaccard_ci": bootstrap_mean_ci(
            [record["delta_q_jaccard"] for record in gated_records], args.seed + 2
        ),
        "gated_edit_ci": bootstrap_mean_ci(
            [record["delta_q_edit"] for record in gated_records], args.seed + 3
        ),
        "transition_summaries": summaries,
        "topology_rule": [
            "abs delta components",
            "abs delta Laplacian energy",
            "abs delta neighbor support",
            "abs delta max gap",
            "graph distance",
            "negative opportunity score tie-break",
        ],
        "interpretation_only": True,
    }
    write_json(output_dir / "summary.json", pooled)
    with (output_dir / "action_records.jsonl").open("w", encoding="utf-8") as stream:
        for summary in summaries:
            stream.write(json.dumps(summary, sort_keys=True) + "\n")
    write_report(output_dir / "action_report.md", summaries, pooled)
    print(f"Regime-gated action test: {output_dir}")


if __name__ == "__main__":
    main()
