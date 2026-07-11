from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


REGIME_BY_TRANSITION = {
    "reordered": "fragile",
    "deleted": "fragile",
    "inserted": "reconfigurable",
    "multiple_simultaneous_edits": "reconfigurable",
    "contradictory_insertion": "degenerate_recovery",
    "semantic_replacement": "degenerate_recovery",
    "return_to_prior": "degenerate_recovery",
}

TOPOLOGY_FEATURES = [
    "delta_components",
    "delta_laplacian_energy",
    "delta_neighbor_support",
    "delta_max_gap",
    "graph_distance",
]


def minmax(values: list[float]) -> list[float]:
    low = min(values)
    high = max(values)
    if high == low:
        return [0.0] * len(values)
    return [(value - low) / (high - low) for value in values]


def score_transition(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = {
        feature: minmax(
            [abs(float(record[feature])) for record in records]
        )
        for feature in TOPOLOGY_FEATURES
    }
    opportunity = minmax([float(record["opportunity_score"]) for record in records])
    regime_values = [
        sum(normalized[feature][index] for feature in TOPOLOGY_FEATURES)
        / len(TOPOLOGY_FEATURES)
        for index in range(len(records))
    ]
    median_cost = statistics.median(regime_values)
    scored = []
    for index, record in enumerate(records):
        topology_cost = regime_values[index]
        uncertainty = abs(topology_cost - median_cost)
        state_gain = opportunity[index]
        score = state_gain - 0.75 * topology_cost - 0.25 * uncertainty
        scored_record = dict(record)
        scored_record.update(
            {
                "state_gain_proxy": state_gain,
                "topology_cost": topology_cost,
                "uncertainty_proxy": uncertainty,
                "safe_action_score": score,
                "score_weights": {
                    "state_gain": 1.0,
                    "topology_cost": -0.75,
                    "uncertainty": -0.25,
                },
            }
        )
        scored.append(scored_record)
    return scored


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Regime-conditioned action scorer v2",
        "",
        "Offline replay only. The v1 regime gate remains authoritative: fragile regimes freeze, reconfigurable regimes may score safe swaps, and recovery regimes use add-only actions.",
        "",
        "## Scoring rule",
        "",
        "`safe_action_score = state_gain_proxy - 0.75 * topology_cost - 0.25 * uncertainty_proxy`",
        "",
        "The score uses normalized opportunity and topology features only. It does not use measured Gamma or output quality.",
        "",
        "| Transition | Regime | Action | Remove | Add | Score | Gamma edit |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for result in summary["selected_actions"]:
        gamma = result.get("gamma_edit")
        gamma_text = "n/a" if gamma is None else f"{gamma:+.4f}"
        lines.append(
            f"| {result['transition_type']} | {result['regime']} | {result['action']} | {result.get('remove_block', 'n/a')} | {result.get('add_block', 'n/a')} | {result.get('safe_action_score', 0.0):+.4f} | {gamma_text} |"
        )
    lines.extend(
        [
            "",
            "## Reconfigurable replay comparison",
            "",
            "| Transition | v1 gated Gamma edit | v2 scored Gamma edit | v2 minus v1 |",
            "|---|---:|---:|---:|",
        ]
    )
    for result in summary["reconfigurable_comparison"]:
        lines.append(
            f"| {result['transition_type']} | {result['v1_gamma_edit']:+.4f} | {result['v2_gamma_edit']:+.4f} | {result['difference']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "This replay is not a prospective quality claim. The sample is small and the action score is a fixed safety-oriented proxy, not a fitted Delta-Q predictor.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--topology-records",
        type=Path,
        default=Path("experiments/graphlb_cacheblend/evidence/causal_topology_v1/topology_records.jsonl"),
    )
    parser.add_argument(
        "--action-records",
        type=Path,
        default=Path("experiments/graphlb_cacheblend/evidence/causal_regime_gated_action_v1/action_records.jsonl"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/graphlb_cacheblend/evidence/causal_action_scorer_v2"),
    )
    args = parser.parse_args()
    topology_records = load_jsonl(args.topology_records)
    action_summaries = load_jsonl(args.action_records)
    by_transition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in topology_records:
        by_transition[record["transition_type"]].append(record)
    action_by_transition = {
        record["transition_type"]: record for record in action_summaries
    }

    selected_actions = []
    reconfigurable_comparison = []
    scored_records = []
    for transition, regime in REGIME_BY_TRANSITION.items():
        if regime == "fragile":
            selected_actions.append(
                {
                    "transition_type": transition,
                    "regime": regime,
                    "action": "freeze",
                    "safe_action_score": 0.0,
                    "gamma_edit": 0.0,
                }
            )
            continue
        if regime == "reconfigurable":
            scored = score_transition(by_transition[transition])
            scored_records.extend(scored)
            best = max(scored, key=lambda record: record["safe_action_score"])
            v1_gated = action_by_transition[transition]["gated"]
            reconfigurable_comparison.append(
                {
                    "transition_type": transition,
                    "v1_gamma_edit": float(v1_gated["delta_q_edit"]),
                    "v2_gamma_edit": float(best["gamma_edit"]),
                    "difference": float(best["gamma_edit"])
                    - float(v1_gated["delta_q_edit"]),
                }
            )
            selected_actions.append(
                {
                    "transition_type": transition,
                    "regime": regime,
                    "action": "scored_topology_swap",
                    "remove_block": best["remove_block"],
                    "add_block": best["add_block"],
                    "safe_action_score": best["safe_action_score"],
                    "gamma_edit": best["gamma_edit"],
                    "gamma_jaccard": best["gamma_jaccard"],
                    "state_gain_proxy": best["state_gain_proxy"],
                    "topology_cost": best["topology_cost"],
                    "uncertainty_proxy": best["uncertainty_proxy"],
                }
            )
            continue
        gated = action_by_transition[transition]["gated"]
        selected_actions.append(
            {
                "transition_type": transition,
                "regime": regime,
                "action": gated["action"],
                "add_block": gated.get("add_block"),
                "safe_action_score": gated.get("candidate_opportunity_score", 0.0),
                "gamma_edit": gated.get("delta_q_edit"),
                "gamma_jaccard": gated.get("delta_q_jaccard"),
            }
        )

    summary = {
        "record_count": len(topology_records),
        "selected_actions": selected_actions,
        "reconfigurable_comparison": reconfigurable_comparison,
        "scored_candidate_records": scored_records,
        "gate": {
            "fragile": "freeze_only",
            "reconfigurable": "score_safe_swaps",
            "degenerate_recovery": "add_only_recovery",
        },
        "weights": {
            "state_gain": 1.0,
            "topology_cost": -0.75,
            "uncertainty": -0.25,
        },
        "offline_replay_only": True,
        "not_for_deployment": True,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / "scored_candidates.jsonl").write_text(
        "\n".join(json.dumps(record, sort_keys=True) for record in scored_records)
        + "\n",
        encoding="utf-8",
    )
    write_report(args.output_dir / "action_scorer_report.md", summary)
    print(f"Regime-conditioned action scorer: {args.output_dir}")


if __name__ == "__main__":
    main()
