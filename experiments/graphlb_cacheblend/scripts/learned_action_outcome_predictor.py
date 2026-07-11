from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


REGIME_BY_TRANSITION = {
    "reordered": "fragile",
    "deleted": "fragile",
    "inserted": "reconfigurable",
    "multiple_simultaneous_edits": "reconfigurable",
    "contradictory_insertion": "degenerate_recovery",
}

NUMERIC_FEATURES = [
    "opportunity_score",
    "necessity_score",
    "graph_distance",
    "delta_components",
    "delta_laplacian_energy",
    "delta_neighbor_support",
    "delta_max_gap",
    "residual_difference",
    "coherence_difference",
    "pressure_difference",
    "neighborhood_similarity",
    "selected_neighbor_count_difference",
]


def value(record: dict[str, Any], feature: str) -> float:
    raw = record.get(feature, 0.0)
    return 0.0 if raw is None else float(raw)


def design_matrix(
    records: list[dict[str, Any]],
    mean: np.ndarray | None = None,
    scale: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    numeric = np.asarray(
        [[value(record, feature) for feature in NUMERIC_FEATURES] for record in records],
        dtype=np.float64,
    )
    if mean is None:
        mean = numeric.mean(axis=0)
    if scale is None:
        scale = numeric.std(axis=0)
        scale[scale == 0.0] = 1.0
    normalized = (numeric - mean) / scale
    regime = np.asarray(
        [
            [
                float(record["regime"] == "fragile"),
                float(record["regime"] == "reconfigurable"),
            ]
            for record in records
        ],
        dtype=np.float64,
    )
    intercept = np.ones((len(records), 1), dtype=np.float64)
    return np.concatenate([intercept, normalized, regime], axis=1), mean, scale


def ridge_fit(matrix: np.ndarray, target: np.ndarray, alpha: float) -> np.ndarray:
    penalty = np.eye(matrix.shape[1], dtype=np.float64) * alpha
    penalty[0, 0] = 0.0
    return np.linalg.solve(matrix.T @ matrix + penalty, matrix.T @ target)


def bootstrap_predictions(
    train: list[dict[str, Any]],
    test: list[dict[str, Any]],
    alpha: float,
    bootstrap_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    base_matrix, mean, scale = design_matrix(train)
    test_matrix, _, _ = design_matrix(test, mean, scale)
    target = np.asarray([float(record["gamma_edit"]) for record in train])
    rng = np.random.default_rng(seed)
    predictions = []
    for _ in range(bootstrap_samples):
        sample = rng.integers(0, len(train), size=len(train))
        coefficients = ridge_fit(base_matrix[sample], target[sample], alpha)
        predictions.append(test_matrix @ coefficients)
    ensemble = np.asarray(predictions)
    return ensemble.mean(axis=0), ensemble.std(axis=0, ddof=0)


def spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) < 3:
        return None

    def ranks(values: list[float]) -> list[float]:
        ordered = sorted(enumerate(values), key=lambda pair: pair[1])
        output = [0.0] * len(values)
        index = 0
        while index < len(ordered):
            end = index + 1
            while end < len(ordered) and ordered[end][1] == ordered[index][1]:
                end += 1
            rank = (index + end - 1) / 2.0 + 1.0
            for position in range(index, end):
                output[ordered[position][0]] = rank
            index = end
        return output

    left_rank = ranks(left)
    right_rank = ranks(right)
    left_mean = sum(left_rank) / len(left_rank)
    right_mean = sum(right_rank) / len(right_rank)
    numerator = sum(
        (a - left_mean) * (b - right_mean)
        for a, b in zip(left_rank, right_rank)
    )
    left_norm = math.sqrt(sum((a - left_mean) ** 2 for a in left_rank))
    right_norm = math.sqrt(sum((b - right_mean) ** 2 for b in right_rank))
    if left_norm == 0.0 or right_norm == 0.0:
        return None
    return numerator / (left_norm * right_norm)


def write_report(path: Path, summary: dict[str, Any]) -> None:
    metrics = summary["policy_metrics"]
    lines = [
        "# Learned action outcome predictor v1",
        "",
        "This is leave-one-transition-out evaluation of a bootstrap ridge ensemble over the 30 observed swap actions. The gate remains authoritative: only reconfigurable regimes may execute a predicted-positive swap.",
        "",
        "## Model and selective policy",
        "",
        f"Ridge alpha: `{summary['ridge_alpha']}`; bootstrap models: `{summary['bootstrap_samples']}`; action threshold: `{summary['action_threshold']}`; maximum uncertainty: `{summary['max_uncertainty']}`.",
        "",
        "A held-out transition executes its highest-scoring candidate only when the predicted Delta-Q exceeds the threshold and bootstrap uncertainty is below the limit. Otherwise it freezes.",
        "",
        "## Leave-one-transition-out decisions",
        "",
        "| Held transition | Regime | Decision | Predicted dQ | Uncertainty | Realized Gamma edit |",
        "|---|---|---|---:|---:|---:|",
    ]
    for decision in summary["decisions"]:
        prediction = decision.get("predicted_gamma_edit")
        uncertainty = decision.get("prediction_uncertainty")
        lines.append(
            f"| {decision['transition_type']} | {decision['regime']} | {decision['decision']} | {('n/a' if prediction is None else f'{prediction:+.4f}')} | {('n/a' if uncertainty is None else f'{uncertainty:.4f}')} | {decision['realized_gamma_edit']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Selective-policy metrics",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Beneficial-action precision | {metrics['beneficial_action_precision']} |",
            f"| Harmful false-positive rate | {metrics['harmful_false_positive_rate']} |",
            f"| Harmful rate among executed actions | {metrics['harmful_rate_among_executed']} |",
            f"| Abstention rate | {metrics['abstention_rate']} |",
            f"| Mean realized Gamma edit | {metrics['mean_realized_gamma_edit']:+.4f} |",
            f"| Worst-case realized Gamma edit | {metrics['worst_case_realized_gamma_edit']:+.4f} |",
            f"| Candidate prediction RMSE | {summary['candidate_prediction_rmse']:.4f} |",
            f"| Candidate prediction Spearman | {summary['candidate_prediction_spearman']} |",
            "",
            "Add-only recovery actions are not included in the learned swap dataset because their candidate-level labels are not yet available. This is an outcome-prediction prototype, not a deployment recommendation.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--records",
        type=Path,
        default=Path("experiments/graphlb_cacheblend/evidence/causal_topology_v1/topology_records.jsonl"),
    )
    parser.add_argument("--ridge-alpha", type=float, default=4.0)
    parser.add_argument("--bootstrap-samples", type=int, default=128)
    parser.add_argument("--action-threshold", type=float, default=0.05)
    parser.add_argument("--max-uncertainty", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=173)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/graphlb_cacheblend/evidence/causal_action_outcome_predictor_v1"),
    )
    args = parser.parse_args()
    records = [
        json.loads(line)
        for line in args.records.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for record in records:
        record["regime"] = REGIME_BY_TRANSITION[record["transition_type"]]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[record["transition_type"]].append(record)

    predictions = []
    decisions = []
    epsilon = 1e-6
    for fold_number, (transition, test) in enumerate(sorted(groups.items())):
        train = [
            record
            for other, group in groups.items()
            if other != transition
            for record in group
        ]
        mean, uncertainty = bootstrap_predictions(
            train,
            test,
            args.ridge_alpha,
            args.bootstrap_samples,
            args.seed + fold_number,
        )
        fold_records = []
        for record, predicted, stddev in zip(test, mean, uncertainty):
            enriched = dict(record)
            enriched.update(
                {
                    "held_out_transition": transition,
                    "predicted_gamma_edit": float(predicted),
                    "prediction_uncertainty": float(stddev),
                }
            )
            predictions.append(enriched)
            fold_records.append(enriched)
        regime = fold_records[0]["regime"]
        if regime != "reconfigurable":
            decisions.append(
                {
                    "transition_type": transition,
                    "regime": regime,
                    "decision": "freeze_by_gate",
                    "predicted_gamma_edit": None,
                    "prediction_uncertainty": None,
                    "realized_gamma_edit": 0.0,
                }
            )
            continue
        best = max(fold_records, key=lambda record: record["predicted_gamma_edit"])
        execute = (
            best["predicted_gamma_edit"] > args.action_threshold
            and best["prediction_uncertainty"] <= args.max_uncertainty
        )
        decisions.append(
            {
                "transition_type": transition,
                "regime": regime,
                "decision": "execute_swap" if execute else "freeze_by_threshold",
                "remove_block": best["remove_block"],
                "add_block": best["add_block"],
                "predicted_gamma_edit": best["predicted_gamma_edit"],
                "prediction_uncertainty": best["prediction_uncertainty"],
                "realized_gamma_edit": float(best["gamma_edit"]) if execute else 0.0,
                "counterfactual_gamma_edit": float(best["gamma_edit"]),
            }
        )

    executed = [decision for decision in decisions if decision["decision"] == "execute_swap"]
    harmful_candidates = [record for record in records if record["gamma_edit"] < -epsilon]
    harmful_executed = [
        decision for decision in executed if decision["realized_gamma_edit"] < -epsilon
    ]
    beneficial_executed = [
        decision for decision in executed if decision["realized_gamma_edit"] > epsilon
    ]
    realized = [float(decision["realized_gamma_edit"]) for decision in decisions]
    actual = [float(record["gamma_edit"]) for record in predictions]
    predicted = [float(record["predicted_gamma_edit"]) for record in predictions]
    rmse = math.sqrt(
        sum((actual_value - predicted_value) ** 2 for actual_value, predicted_value in zip(actual, predicted))
        / len(actual)
    )
    summary = {
        "record_count": len(records),
        "fold_count": len(groups),
        "ridge_alpha": args.ridge_alpha,
        "bootstrap_samples": args.bootstrap_samples,
        "action_threshold": args.action_threshold,
        "max_uncertainty": args.max_uncertainty,
        "decisions": decisions,
        "candidate_predictions": predictions,
        "candidate_prediction_rmse": rmse,
        "candidate_prediction_spearman": spearman(predicted, actual),
        "policy_metrics": {
            "beneficial_action_precision": None
            if not executed
            else len(beneficial_executed) / len(executed),
            "harmful_false_positive_rate": len(harmful_executed)
            / max(len(harmful_candidates), 1),
            "harmful_rate_among_executed": None
            if not executed
            else len(harmful_executed) / len(executed),
            "abstention_rate": sum(
                decision["decision"] != "execute_swap" for decision in decisions
            )
            / len(decisions),
            "mean_realized_gamma_edit": sum(realized) / len(realized),
            "worst_case_realized_gamma_edit": min(realized),
        },
        "gate": {
            "fragile": "freeze_only",
            "reconfigurable": "selective_learned_swap",
            "degenerate_recovery": "add_only_pending_labeled_dataset",
        },
        "add_only_recovery_included": False,
        "not_for_deployment": True,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / "candidate_predictions.jsonl").write_text(
        "\n".join(json.dumps(record, sort_keys=True) for record in predictions)
        + "\n",
        encoding="utf-8",
    )
    write_report(args.output_dir / "outcome_predictor_report.md", summary)
    print(f"Learned action outcome predictor: {args.output_dir}")


if __name__ == "__main__":
    main()
