from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


REGIME_BY_TRANSITION = {
    "reordered": "fragile",
    "deleted": "fragile",
    "inserted": "reconfigurable",
    "multiple_simultaneous_edits": "reconfigurable",
    "contradictory_insertion": "contradictory",
}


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


def spearman(records: list[dict[str, Any]], feature: str, target: str) -> float | None:
    values = [
        (float(record[feature]), float(record[target]))
        for record in records
        if record.get(feature) is not None and record.get(target) is not None
    ]
    if len(values) < 3:
        return None
    left = rank_values([value[0] for value in values])
    right = rank_values([value[1] for value in values])
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right))
    left_norm = math.sqrt(sum((a - left_mean) ** 2 for a in left))
    right_norm = math.sqrt(sum((b - right_mean) ** 2 for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return None
    return numerator / (left_norm * right_norm)


def regime_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for record in records:
        enriched = dict(record)
        enriched["regime"] = REGIME_BY_TRANSITION.get(
            record["transition_type"], "unknown"
        )
        output.append(enriched)
    return output


def fit_interaction_model(records: list[dict[str, Any]]) -> dict[str, Any]:
    names = [
        "intercept",
        "delta_laplacian_energy",
        "delta_neighbor_support",
        "graph_distance",
        "regime_reconfigurable",
        "regime_contradictory",
        "delta_laplacian_x_reconfigurable",
        "delta_laplacian_x_contradictory",
        "delta_neighbor_x_reconfigurable",
        "delta_neighbor_x_contradictory",
    ]
    rows = []
    target = []
    for record in records:
        regime = record["regime"]
        laplacian = float(record["delta_laplacian_energy"])
        neighbor = float(record["delta_neighbor_support"])
        rows.append(
            [
                1.0,
                laplacian,
                neighbor,
                float(record["graph_distance"]),
                float(regime == "reconfigurable"),
                float(regime == "contradictory"),
                laplacian * float(regime == "reconfigurable"),
                laplacian * float(regime == "contradictory"),
                neighbor * float(regime == "reconfigurable"),
                neighbor * float(regime == "contradictory"),
            ]
        )
        target.append(float(record["gamma_edit"]))
    matrix = np.asarray(rows, dtype=np.float64)
    values = np.asarray(target, dtype=np.float64)
    coefficients, residuals, rank, singular_values = np.linalg.lstsq(
        matrix, values, rcond=None
    )
    predictions = matrix @ coefficients
    residual = values - predictions
    total_sum = float(np.sum((values - np.mean(values)) ** 2))
    residual_sum = float(np.sum(residual**2))
    return {
        "formula": "Gamma_edit ~ d_laplacian + d_neighbor + graph_distance + regime + d_laplacian*regime + d_neighbor*regime",
        "n": len(records),
        "rank": int(rank),
        "condition_number": float(np.linalg.cond(matrix)),
        "r_squared_in_sample": None
        if total_sum == 0.0
        else 1.0 - residual_sum / total_sum,
        "rmse_in_sample": float(np.sqrt(np.mean(residual**2))),
        "coefficients": {
            name: float(value) for name, value in zip(names, coefficients)
        },
        "singular_values": [float(value) for value in singular_values],
        "interpretation_only": True,
        "not_for_deployment": True,
    }


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Regime-conditioned topology analysis",
        "",
        "Offline interpretation of the 30 completed pairwise swaps. No new model runs were launched and no controller was changed.",
        "",
        "## Regime definitions",
        "",
        "| Regime | Transitions | n | Mean Gamma edit |",
        "|---|---|---:|---:|",
    ]
    for regime, values in summary["regimes"].items():
        lines.append(
            f"| {regime} | {', '.join(values['transitions'])} | {values['n']} | {values['mean_gamma_edit']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Within-regime Spearman correlations",
            "",
            "| Regime | Feature | Gamma Jaccard | Gamma edit |",
            "|---|---|---:|---:|",
        ]
    )
    for regime, values in summary["regimes"].items():
        for feature, correlations in values["correlations"].items():
            lines.append(
                f"| {regime} | {feature} | {correlations['gamma_jaccard']} | {correlations['gamma_edit']} |"
            )
    lines.extend(
        [
            "",
            "## Small interaction model",
            "",
            f"Formula: `{summary['model']['formula']}`",
            "",
            f"In-sample R2: `{summary['model']['r_squared_in_sample']}`; RMSE: `{summary['model']['rmse_in_sample']}`; rank: `{summary['model']['rank']}`; condition number: `{summary['model']['condition_number']:.2f}`.",
            "",
            "| Coefficient | Estimate |",
            "|---|---:|",
        ]
    )
    for name, value in summary["model"]["coefficients"].items():
        lines.append(f"| {name} | {value:+.6f} |")
    lines.extend(
        [
            "",
            "This model is descriptive only. The sample is small, transition-conditioned, and selected-set conditioned; coefficients are not deployment rules.",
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
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/graphlb_cacheblend/evidence/causal_regime_topology_v1"),
    )
    args = parser.parse_args()
    records = [
        json.loads(line)
        for line in args.records.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    records = regime_records(records)
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(record["regime"], []).append(record)
    features = [
        "delta_laplacian_energy",
        "delta_neighbor_support",
        "graph_distance",
        "delta_max_gap",
        "residual_difference",
    ]
    regime_summary = {}
    for regime, group in sorted(groups.items()):
        regime_summary[regime] = {
            "transitions": sorted({record["transition_type"] for record in group}),
            "n": len(group),
            "mean_gamma_edit": sum(record["gamma_edit"] for record in group)
            / len(group),
            "correlations": {
                feature: {
                    "gamma_jaccard": spearman(group, feature, "gamma_jaccard"),
                    "gamma_edit": spearman(group, feature, "gamma_edit"),
                }
                for feature in features
            },
        }
    summary = {
        "record_count": len(records),
        "regimes": regime_summary,
        "model": fit_interaction_model(records),
        "interpretation_only": True,
        "not_for_deployment": True,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_report(args.output_dir / "regime_topology_report.md", summary)
    print(f"Regime topology analysis: {args.output_dir}")


if __name__ == "__main__":
    main()
