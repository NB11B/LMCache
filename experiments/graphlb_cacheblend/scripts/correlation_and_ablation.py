import json
import numpy as np
import scipy.stats as stats
from sklearn.metrics import (
    roc_auc_score,
    matthews_corrcoef
)
from pathlib import Path

GRAPHLB_LAMBDA = 0.859

def percentile_rank(x):
    if len(x) <= 1:
        return np.zeros_like(x)
    return (stats.rankdata(x, method='average') - 1.0) / (len(x) - 1)

def main():
    node_log_path = Path("outputs/graphlb_cacheblend/shadow_logs/shadow_node_log.jsonl")
    if not node_log_path.exists():
        print(f"Error: {node_log_path} does not exist.")
        return

    node_records = []
    with node_log_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                node_records.append(json.loads(line))

    # Group by request
    requests = {}
    for rec in node_records:
        ts = rec["timestamp"]
        if ts not in requests:
            requests[ts] = []
        requests[ts].append(rec)

    # Collect lists
    all_rho = []
    all_R = []
    all_H = []
    all_Omega = []
    all_P = []
    all_h = []
    all_y = []

    for ts, blocks in requests.items():
        blocks = sorted(blocks, key=lambda x: x["block_index"])
        rho = [b["coherence"] for b in blocks]
        R = [b["residual"] for b in blocks]
        H = [b["entropy"] for b in blocks]
        Omega = [b["curvature"] for b in blocks]
        P = [b["pressure_score"] for b in blocks]
        h = [b["recursive_pressure"] for b in blocks]
        y = [b["block_error"] for b in blocks]

        all_rho.extend(rho)
        all_R.extend(R)
        all_H.extend(H)
        all_Omega.extend(Omega)
        all_P.extend(P)
        all_h.extend(h)
        all_y.extend(y)

    variables = {
        "rho": np.array(all_rho),
        "R": np.array(all_R),
        "H": np.array(all_H),
        "Omega": np.array(all_Omega),
        "P": np.array(all_P),
        "h": np.array(all_h),
        "y": np.array(all_y)
    }

    names = ["rho", "R", "H", "Omega", "P", "h", "y"]

    print("--- Correlation Matrix (Spearman) ---")
    header = "| " + " | ".join([""] + names) + " |"
    sep = "| :--- | " + " | ".join([":---:"] * len(names)) + " |"
    print(header)
    print(sep)

    for row_name in names:
        row_str = f"| {row_name} |"
        for col_name in names:
            val, _ = stats.spearmanr(variables[row_name], variables[col_name])
            row_str += f" {val:.4f} |"
        print(row_str)

    # Ground truth binary targets: global/overall top 15% errors per request
    all_y_bin = np.zeros(len(all_y))
    idx = 0
    for ts, blocks in requests.items():
        n = len(blocks)
        y_req = variables["y"][idx : idx + n]
        top_k = max(1, int(n * 0.15))
        top_indices = np.argsort(y_req)[-top_k:]
        all_y_bin[idx + top_indices] = 1
        idx += n

    # Helper to evaluate a scorer
    def evaluate_scorer(score_fn):
        pred_scores = []
        idx = 0
        for ts, blocks in requests.items():
            n = len(blocks)

            rho_req = variables["rho"][idx : idx + n]
            R_req = variables["R"][idx : idx + n]
            Omega_req = variables["Omega"][idx : idx + n]
            H_req = variables["H"][idx : idx + n]

            rho_rank = percentile_rank(rho_req)
            R_rank = percentile_rank(R_req)
            Omega_rank = percentile_rank(Omega_req)
            H_rank = percentile_rank(H_req)

            scores = score_fn(rho_rank, R_rank, Omega_rank, H_rank)
            pred_scores.extend(scores)
            idx += n

        pred_scores = np.array(pred_scores)
        auc_roc = roc_auc_score(all_y_bin, pred_scores)

        # Selection of top 15% predictions per request
        pred_bin = np.zeros_like(pred_scores)
        idx = 0
        total_error_mass_captured = 0.0
        total_error_mass = 0.0
        for ts, blocks in requests.items():
            n = len(blocks)
            pred_req = pred_scores[idx : idx + n]
            y_req = variables["y"][idx : idx + n]

            top_k = max(1, int(n * 0.15))
            top_indices = np.argsort(pred_req)[-top_k:]
            pred_bin[idx + top_indices] = 1

            total_error_mass_captured += np.sum(y_req[top_indices])
            total_error_mass += np.sum(y_req)
            idx += n

        error_mass_ratio = total_error_mass_captured / (total_error_mass + 1e-9)
        mcc = matthews_corrcoef(all_y_bin, pred_bin)

        return auc_roc, mcc, error_mass_ratio

    ablation_results = [
        {
            "Model": "Residual only",
            "Formula": "R_rank",
            "Eval": evaluate_scorer(lambda rho, R, Omega, H: R),
        },
        {
            "Model": "Coherence boundary only",
            "Formula": "1-rho_rank",
            "Eval": evaluate_scorer(lambda rho, R, Omega, H: 1.0 - rho),
        },
        {
            "Model": "graphlb_residual_boundary_v1",
            "Formula": "0.859*R_rank + 0.141*(1-rho_rank)",
            "Eval": evaluate_scorer(
                lambda rho, R, Omega, H: GRAPHLB_LAMBDA * R
                + (1.0 - GRAPHLB_LAMBDA) * (1.0 - rho)
            ),
        },
        {
            "Model": "v1 + Curvature diagnostic",
            "Formula": "v1 + 0.05*Omega_rank",
            "Eval": evaluate_scorer(
                lambda rho, R, Omega, H: GRAPHLB_LAMBDA * R
                + (1.0 - GRAPHLB_LAMBDA) * (1.0 - rho)
                + 0.05 * Omega
            ),
        },
        {
            "Model": "v1 + Entropy diagnostic",
            "Formula": "v1 - 0.05*H_rank",
            "Eval": evaluate_scorer(
                lambda rho, R, Omega, H: GRAPHLB_LAMBDA * R
                + (1.0 - GRAPHLB_LAMBDA) * (1.0 - rho)
                - 0.05 * H
            ),
        },
    ]

    print("\n--- Ablation Study ---")
    print("| Model | Formula | ROC-AUC | MCC | Error Mass Captured |")
    print("| :--- | :--- | :---: | :---: | :---: |")
    for res in ablation_results:
        roc, mcc, mass = res["Eval"]
        print(f"| {res['Model']} | `{res['Formula']}` | {roc:.4f} | {mcc:.4f} | {mass:.4f} |")

if __name__ == "__main__":
    main()
