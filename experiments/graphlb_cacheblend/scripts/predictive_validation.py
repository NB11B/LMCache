import json
import numpy as np
import scipy.stats as stats
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_curve,
    auc,
    precision_score,
    recall_score,
    f1_score,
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
    request_log_path = Path("outputs/graphlb_cacheblend/shadow_logs/shadow_request_log.jsonl")

    if not node_log_path.exists():
        print(f"Error: {node_log_path} does not exist. Run a benchmark first.")
        return

    # Load node records
    node_records = []
    with node_log_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                node_records.append(json.loads(line))

    # Group by request timestamp
    requests = {}
    for rec in node_records:
        ts = rec["timestamp"]
        if ts not in requests:
            requests[ts] = []
        requests[ts].append(rec)

    print(f"Loaded {len(node_records)} node records grouped into {len(requests)} requests.")

    # We will collect block-level arrays for all blocks across all requests
    all_P = []
    all_h = []
    all_R = []
    all_Omega = []
    all_rho = []
    all_H = []
    all_L_graphlb = []
    all_y = []

    # We will also compute metrics within each request and average them
    req_spearman_P = []
    req_pearson_P = []
    req_auc_P = []

    for ts, blocks in requests.items():
        # Sort blocks by block_index
        blocks = sorted(blocks, key=lambda x: x["block_index"])

        P = np.array([b["pressure_score"] for b in blocks])
        h = np.array([b["recursive_pressure"] for b in blocks])
        R = np.array([b["residual"] for b in blocks])
        Omega = np.array([b["curvature"] for b in blocks])
        rho = np.array([b["coherence"] for b in blocks])
        H = np.array([b["entropy"] for b in blocks])
        y = np.array([b["block_error"] for b in blocks])

        # Compute local GraphLB score using percentile ranks
        rho_rank = percentile_rank(rho)
        R_rank = percentile_rank(R)
        L_graphlb = (
            GRAPHLB_LAMBDA * R_rank
            + (1.0 - GRAPHLB_LAMBDA) * (1.0 - rho_rank)
        )

        all_P.extend(P)
        all_h.extend(h)
        all_R.extend(R)
        all_Omega.extend(Omega)
        all_rho.extend(rho)
        all_H.extend(H)
        all_L_graphlb.extend(L_graphlb)
        all_y.extend(y)

        # Calculate within-request correlation if variation exists
        if len(y) > 1 and np.std(y) > 0 and np.std(P) > 0:
            sp, _ = stats.spearmanr(P, y)
            pe, _ = stats.pearsonr(P, y)
            req_spearman_P.append(sp)
            req_pearson_P.append(pe)

            # Define ground truth target: top 15% error blocks
            y_bin = np.zeros_like(y)
            top_k = max(1, int(len(y) * 0.15))
            top_indices = np.argsort(y)[-top_k:]
            y_bin[top_indices] = 1

            if np.sum(y_bin) > 0 and np.sum(y_bin) < len(y_bin):
                req_auc_P.append(roc_auc_score(y_bin, P))

    all_P = np.array(all_P)
    all_h = np.array(all_h)
    all_R = np.array(all_R)
    all_Omega = np.array(all_Omega)
    all_rho = np.array(all_rho)
    all_H = np.array(all_H)
    all_L_graphlb = np.array(all_L_graphlb)
    all_y = np.array(all_y)

    # Ground truth binary targets: global/overall top 15% errors per request
    all_y_bin = np.zeros_like(all_y)
    idx = 0
    for ts, blocks in requests.items():
        n = len(blocks)
        y_req = all_y[idx : idx + n]
        top_k = max(1, int(n * 0.15))
        top_indices = np.argsort(y_req)[-top_k:]
        all_y_bin[idx + top_indices] = 1
        idx += n

    # Define Predictors
    predictors = {
        "P (Pressure)": all_P,
        "h (Recursive Pressure)": all_h,
        "R (Residual)": all_R,
        "Omega (Curvature)": all_Omega,
        "H (Entropy)": all_H,
        "rho (Coherence)": all_rho,
        "L_graphlb v1 (Residual + Boundary)": all_L_graphlb,
    }

    report = []
    report.append("# GraphLB Predictive Validation Report\n")
    report.append("This report evaluates the predictive value of GraphLB state variables against the actual key-value reconstruction error relative to the teacher model.\n")
    report.append("## Statistical Correlation with Continuous KV Error\n")
    report.append("| Predictor | Spearman R | Pearson R |")
    report.append("| :--- | :---: | :---: |")

    for name, pred in predictors.items():
        sp, _ = stats.spearmanr(pred, all_y)
        pe, _ = stats.pearsonr(pred, all_y)
        report.append(f"| {name} | {sp:.4f} | {pe:.4f} |")

    report.append("\n## Binary Classification of Top 15% Recomputation Targets\n")
    report.append("| Predictor | ROC-AUC | PR-AUC | Precision | Recall | F1-Score | Matthews CC (MCC) | Error Mass Captured |")
    report.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for name, pred in predictors.items():
        auc_roc = roc_auc_score(all_y_bin, pred)

        # PR-AUC
        precisions, recalls, _ = precision_recall_curve(all_y_bin, pred)
        auc_pr = auc(recalls, precisions)

        # Selection of top 15% predictions per request
        pred_bin = np.zeros_like(pred)
        idx = 0
        total_error_mass_captured = 0.0
        total_error_mass = 0.0

        for ts, blocks in requests.items():
            n = len(blocks)
            pred_req = pred[idx : idx + n]
            y_req = all_y[idx : idx + n]

            top_k = max(1, int(n * 0.15))
            top_indices = np.argsort(pred_req)[-top_k:]
            pred_bin[idx + top_indices] = 1

            # Error mass calculation
            total_error_mass_captured += np.sum(y_req[top_indices])
            total_error_mass += np.sum(y_req)
            idx += n

        p_val = precision_score(all_y_bin, pred_bin, zero_division=0)
        r_val = recall_score(all_y_bin, pred_bin, zero_division=0)
        f1 = f1_score(all_y_bin, pred_bin, zero_division=0)
        mcc = matthews_corrcoef(all_y_bin, pred_bin)

        error_mass_ratio = total_error_mass_captured / (total_error_mass + 1e-9)

        report.append(f"| {name} | {auc_roc:.4f} | {auc_pr:.4f} | {p_val:.4f} | {r_val:.4f} | {f1:.4f} | {mcc:.4f} | {error_mass_ratio:.4f} |")

    # Within-request average metrics for P
    report.append("\n## Within-Request Average Metrics (for Pressure Score P)\n")
    report.append(f"- **Average Spearman R**: {np.mean(req_spearman_P):.4f}")
    report.append(f"- **Average Pearson R**: {np.mean(req_pearson_P):.4f}")
    report.append(f"- **Average ROC-AUC (Top-15% target)**: {np.mean(req_auc_P):.4f}\n")

    report_content = "\n".join(report)
    print(report_content)

    # Save report
    out_dir = Path("outputs/graphlb_cacheblend/shadow_logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_file = out_dir / "predictive_validation_report.md"
    report_file.write_text(report_content, encoding="utf-8")
    print(f"\nSaved report to {report_file}")

if __name__ == "__main__":
    main()
