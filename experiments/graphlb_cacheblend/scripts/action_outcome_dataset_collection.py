from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from causal_interaction_mapping import pair_features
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
    downstream_quality,
    intact_validity,
    worker_args,
)


REGIME_BY_TRANSITION = {
    "reordered": "fragile",
    "deleted": "fragile",
    "inserted": "reconfigurable",
    "multiple_simultaneous_edits": "reconfigurable",
    "contradictory_insertion": "recovery",
    "semantic_replacement": "recovery",
    "return_to_prior": "recovery",
}


@dataclass(frozen=True)
class Config:
    transition_type: str
    budget: float
    layer_id: int
    seed: int


def csv_values(value: str, cast: Any) -> list[Any]:
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def outcome_class(delta_edit: float, epsilon: float = 1e-6) -> str:
    if delta_edit > epsilon:
        return "beneficial"
    if delta_edit < -epsilon:
        return "harmful"
    return "neutral"


def topology_delta(
    selected: set[int], nodes: list[dict[str, Any]], remove: int, add: int
) -> dict[str, float]:
    before = structural_state(selected, nodes)
    after = structural_state((selected - {remove}) | {add}, nodes)
    return {
        "delta_components": after["components"] - before["components"],
        "delta_boundary_coverage": after["boundary_coverage"]
        - before["boundary_coverage"],
        "delta_max_gap": after["max_gap"] - before["max_gap"],
        "delta_neighbor_support": after["neighbor_support"]
        - before["neighbor_support"],
        "delta_laplacian_energy": after["laplacian_energy"]
        - before["laplacian_energy"],
    }


def action_candidates(
    nodes: list[dict[str, Any]], selected: set[int], seed: int
) -> list[dict[str, Any]]:
    choices = choose_swap(nodes, selected, seed)
    necessity = choices["causal"]["necessity_scores"]
    opportunity = choices["causal"]["opportunity_scores"]
    by_index = {int(node["block_index"]): node for node in nodes}
    low_remove = min(necessity, key=necessity.get)
    high_remove = max(necessity, key=necessity.get)
    high_add = max(opportunity, key=opportunity.get)
    low_add = min(opportunity, key=opportunity.get)
    middle_add = sorted(opportunity, key=opportunity.get)[len(opportunity) // 2]
    pair_pool = [
        (remove, add)
        for remove in {low_remove, high_remove}
        for add in {high_add, middle_add, low_add}
    ]
    topology_near = min(
        pair_pool,
        key=lambda pair: (
            abs(pair[0] - pair[1]),
            abs(necessity[pair[0]] - opportunity[pair[1]]),
        ),
    )
    topology_far = max(pair_pool, key=lambda pair: abs(pair[0] - pair[1]))
    rng = random.Random(seed)
    random_pair = (rng.choice(sorted(selected)), rng.choice(sorted(opportunity)))
    candidates = [
        {"action_stratum": "causal_extreme", "action_type": "swap", "remove": low_remove, "add": high_add},
        {"action_stratum": "topology_near", "action_type": "swap", "remove": topology_near[0], "add": topology_near[1]},
        {"action_stratum": "topology_far", "action_type": "swap", "remove": topology_far[0], "add": topology_far[1]},
        {"action_stratum": "random_pair", "action_type": "swap", "remove": random_pair[0], "add": random_pair[1]},
        {"action_stratum": "high_opportunity_add", "action_type": "add", "add": high_add},
        {"action_stratum": "low_opportunity_add", "action_type": "add", "add": low_add},
    ]
    unique = []
    seen = set()
    for candidate in candidates:
        key = (candidate["action_type"], candidate.get("remove"), candidate["add"])
        if key in seen:
            continue
        seen.add(key)
        candidate["necessity_score"] = (
            necessity.get(candidate.get("remove"))
            if candidate.get("remove") is not None
            else None
        )
        candidate["opportunity_score"] = opportunity[candidate["add"]]
        if candidate["action_type"] == "swap":
            candidate["pair_features"] = pair_features(
                by_index[candidate["remove"]], by_index[candidate["add"]], selected
            )
            candidate["topology_delta"] = topology_delta(
                selected, nodes, candidate["remove"], candidate["add"]
            )
        unique.append(candidate)
    return unique


def run_add(
    worker: SimpleNamespace,
    transition: Transition,
    action_dir: Path,
    add_index: int,
    selected: set[int],
    teacher: dict[str, Any],
    intact_quality: dict[str, Any],
    layer_id: int,
) -> dict[str, Any]:
    result = launch_worker(
        worker,
        "addition",
        action_dir,
        intervention_operation="add",
        intervened_block=add_index,
    )
    request, _ = target_graphlb_records(action_dir, transition.target_label, layer_id)
    actual = set(request["actual_selected_block_indices"])
    expected = selected | {add_index}
    if actual != expected:
        raise RuntimeError(
            f"Add action changed unexpected blocks: expected={sorted(expected)} actual={sorted(actual)}"
        )
    quality = downstream_quality(result, teacher)
    return {
        "action_quality": quality,
        "delta_q_jaccard": quality["jaccard"] - intact_quality["jaccard"],
        "delta_q_edit": quality["normalized_edit_similarity"]
        - intact_quality["normalized_edit_similarity"],
        "output_hash": result["output_token_ids_sha256"],
    }


def write_report(path: Path, plan: dict[str, Any], records: list[dict[str, Any]]) -> None:
    counts = {label: sum(record["outcome_class"] == label for record in records) for label in ("beneficial", "neutral", "harmful")}
    regimes = {}
    for regime in sorted({record["regime"] for record in records}):
        regimes[regime] = sum(record["regime"] == regime for record in records)
    lines = [
        "# Stratified action-outcome dataset collection",
        "",
        "The collection plan crosses transition regime, recomputation budget, layer, seed, topology stratum, and marginal-score stratum. Outcome balancing is reported after each collection wave because outcome class is observed only after intervention.",
        "",
        f"Planned configurations: {plan['configuration_count']}; planned action upper bound: {plan['estimated_action_count']}; target dataset size: {plan['target_action_count']}.",
        "",
        "| Observed outcome class | Count |",
        "|---|---:|",
    ]
    for label, count in counts.items():
        lines.append(f"| {label} | {count} |")
    lines.extend(["", "| Observed regime | Count |", "|---|---:|"])
    for regime, count in regimes.items():
        lines.append(f"| {regime} | {count} |")
    lines.extend(
        [
            "",
            "This collector is resumable. Future waves should preferentially request underrepresented outcome and topology strata before increasing model complexity.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--transitions", default="all")
    parser.add_argument("--budgets", default="0.05,0.10,0.15,0.20,0.25,0.30")
    parser.add_argument("--layers", default="1,2")
    parser.add_argument("--seeds", default="173,271,509")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--target-action-count", type=int, default=1000)
    parser.add_argument("--max-configs", type=int)
    parser.add_argument("--max-actions", type=int)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    transition_by_name = {transition.name: transition for transition in TRANSITIONS}
    transitions = (
        list(TRANSITIONS)
        if args.transitions == "all"
        else [transition_by_name[name.strip()] for name in args.transitions.split(",")]
    )
    configs = [
        Config(transition.name, budget, layer, seed)
        for transition in transitions
        for budget in csv_values(args.budgets, float)
        for layer in csv_values(args.layers, int)
        for seed in csv_values(args.seeds, int)
    ]
    if args.max_configs is not None:
        configs = configs[: args.max_configs]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_dir or Path("outputs/graphlb_cacheblend/action_dataset_v1") / stamp
    output_dir = output_dir.resolve()
    if output_dir.exists() and not args.resume:
        raise SystemExit(f"Output directory exists; use --resume: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = {
        "policy": POLICY_NAME,
        "lambda": POLICY_LAMBDA,
        "model": MODEL_NAME,
        "configuration_count": len(configs),
        "estimated_action_count": len(configs) * 6,
        "target_action_count": args.target_action_count,
        "actions_per_config_upper_bound": 6,
        "strata": [
            "causal_extreme",
            "topology_near",
            "topology_far",
            "random_pair",
            "high_opportunity_add",
            "low_opportunity_add",
        ],
        "configs": [asdict(config) for config in configs],
    }
    write_json(output_dir / "collection_plan.json", plan)
    dataset_path = output_dir / "dataset.jsonl"
    existing = []
    if dataset_path.exists():
        existing = [
            json.loads(line)
            for line in dataset_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if args.plan_only:
        write_report(output_dir / "collection_report.md", plan, existing)
        print(f"Action dataset plan: {output_dir}")
        return
    completed_ids = {record["action_id"] for record in existing}
    records = list(existing)
    new_action_count = 0
    for config_number, config in enumerate(configs, start=1):
        transition = transition_by_name[config.transition_type]
        config_dir = output_dir / (
            f"{config_number:04d}_{config.transition_type}_b{config.budget:.2f}_l{config.layer_id}_s{config.seed}"
        )
        config_dir.mkdir(parents=True, exist_ok=True)
        worker_args_value = SimpleNamespace(
            budget=config.budget,
            layer_id=config.layer_id,
            max_tokens=args.max_tokens,
            seed=config.seed,
        )
        worker = worker_args(worker_args_value, transition)
        teacher = launch_worker(worker, "teacher", config_dir / "teacher")
        intact_results = []
        intact_requests = []
        intact_nodes = []
        for repeat in range(2):
            intact_dir = config_dir / f"intact_{repeat + 1:02d}"
            result = launch_worker(worker, "intact", intact_dir)
            request, nodes = target_graphlb_records(
                intact_dir, transition.target_label, config.layer_id
            )
            intact_results.append(result)
            intact_requests.append(request)
            intact_nodes.append(nodes)
        if len({result["output_token_ids_sha256"] for result in intact_results}) != 1:
            raise RuntimeError(f"Non-deterministic baseline: {config}")
        intact = intact_results[0]
        selected = set(int(index) for index in intact_requests[0]["frozen_selected_block_indices"])
        nodes = intact_nodes[0]
        intact_quality = downstream_quality(intact, teacher)
        validity = intact_validity(intact_quality, teacher, 1e-6)
        rank_info = rank_context(nodes, selected)
        for action_number, candidate in enumerate(
            action_candidates(nodes, selected, config.seed), start=1
        ):
            action_id = (
                f"{config.transition_type}|b={config.budget:.2f}|l={config.layer_id}|s={config.seed}|"
                f"{candidate['action_stratum']}|r={candidate.get('remove')}|a={candidate['add']}"
            )
            if action_id in completed_ids:
                continue
            action_dir = config_dir / f"action_{action_number:02d}_{candidate['action_stratum']}"
            if candidate["action_type"] == "swap":
                result = run_swap(
                    worker,
                    transition,
                    action_dir,
                    candidate["action_stratum"],
                    candidate["remove"],
                    candidate["add"],
                    selected,
                    nodes,
                    teacher,
                    intact_quality,
                    error_mass(nodes, selected),
                    rank_info,
                )
                action_quality = result["swap_quality"]
                delta_jaccard = result["delta_q_jaccard"]
                delta_edit = result["delta_q_edit"]
            else:
                result = run_add(
                    worker,
                    transition,
                    action_dir,
                    candidate["add"],
                    selected,
                    teacher,
                    intact_quality,
                    config.layer_id,
                )
                action_quality = result["action_quality"]
                delta_jaccard = result["delta_q_jaccard"]
                delta_edit = result["delta_q_edit"]
            record = {
                "action_id": action_id,
                "config": asdict(config),
                "regime": REGIME_BY_TRANSITION[config.transition_type],
                "baseline_validity": validity,
                "selected_count": len(selected),
                "intact_quality": intact_quality,
                "action_quality": action_quality,
                "delta_q_jaccard": delta_jaccard,
                "delta_q_edit": delta_edit,
                "outcome_class": outcome_class(delta_edit),
                **candidate,
            }
            records.append(record)
            completed_ids.add(action_id)
            new_action_count += 1
            with dataset_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
            if args.max_actions is not None and new_action_count >= args.max_actions:
                write_report(output_dir / "collection_report.md", plan, records)
                print(f"Action dataset collection paused: {output_dir}")
                return
    write_report(output_dir / "collection_report.md", plan, records)
    print(f"Action dataset collection complete: {output_dir}")


if __name__ == "__main__":
    main()
