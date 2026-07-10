import json
import numpy as np
import scipy.stats as stats
from pathlib import Path

GRAPHLB_LAMBDA = 0.859

def percentile_rank(x):
    if len(x) <= 1:
        return np.zeros_like(x)
    return (stats.rankdata(x, method='average') - 1.0) / (len(x) - 1)

def edit_distance(seq1, seq2):
    m, n = len(seq1), len(seq2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq1[i - 1] == seq2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[m][n]

def jaccard_similarity(seq1, seq2):
    s1, s2 = set(seq1), set(seq2)
    union = s1.union(s2)
    if not union:
        return 1.0
    return len(s1.intersection(s2)) / len(union)

def analyze_log(node_path, metrics_path, mode):
    # Load metrics jsonl
    req_metrics = {}
    with open(metrics_path, "r") as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                cycle = data["cycle"]
                label = data["label"]
                req_metrics[(cycle, label)] = {
                    "ttft": data["ttft_seconds"],
                    "latency": data["total_request_seconds"],
                    "output": data["generated_output"],
                    "token_ids": data["output_token_ids"]
                }

    # Load node records
    node_records = []
    with open(node_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                node_records.append(json.loads(line))

    req_nodes = {}
    for rec in node_records:
        ts = rec["timestamp"]
        if ts not in req_nodes:
            req_nodes[ts] = []
        req_nodes[ts].append(rec)

    error_masses = []

    for ts, blocks in req_nodes.items():
        blocks = sorted(blocks, key=lambda x: x["block_index"])
        n = len(blocks)
        if n == 0:
            continue

        y = np.array([b["block_error"] for b in blocks])
        total_y = np.sum(y)
        if total_y == 0:
            continue

        if mode == "cacheblend":
            scores = np.array([b["residual"] for b in blocks])
        else: # graphlb
            rho = np.array([b["coherence"] for b in blocks])
            R = np.array([b["residual"] for b in blocks])
            rho_rank = percentile_rank(rho)
            R_rank = percentile_rank(R)
            scores = GRAPHLB_LAMBDA * R_rank + (1.0 - GRAPHLB_LAMBDA) * (1.0 - rho_rank)

        top_k = max(1, int(n * 0.15))
        top_indices = np.argsort(scores)[-top_k:]
        captured = np.sum(y[top_indices])

        error_masses.append(captured / total_y)

    return req_metrics, error_masses

def main():
    # Load teacher reference metrics
    teacher_metrics = {}
    teacher_ref_path = Path("/tmp/teacher_reference.jsonl")
    if teacher_ref_path.exists():
        with open(teacher_ref_path, "r") as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    # For cycle 1 reference, we map label to its token IDs
                    label = data["label"]
                    teacher_metrics[label] = {
                        "output": data["generated_output"],
                        "token_ids": data["output_token_ids"]
                    }

    cb_metrics, cb_masses = analyze_log(
        "/tmp/node_log_cacheblend_15.jsonl",
        "/tmp/fixed_cacheblend_15.jsonl",
        "cacheblend"
    )

    glb_metrics, glb_masses = analyze_log(
        "/tmp/node_log_graphlb_15.jsonl",
        "/tmp/fixed_graphlb_15.jsonl",
        "graphlb"
    )

    # Statistical analysis of error masses
    cb_masses = np.array(cb_masses)
    glb_masses = np.array(glb_masses)

    cb_mean = np.mean(cb_masses)
    glb_mean = np.mean(glb_masses)

    # Delta
    deltas = glb_masses - cb_masses
    delta_mean = np.mean(deltas)
    delta_std = np.std(deltas, ddof=1) if len(deltas) > 1 else 0.0

    # 95% Confidence Interval for delta
    n_samples = len(deltas)
    if n_samples > 1:
        sem = delta_std / np.sqrt(n_samples)
        ci_half = sem * stats.t.ppf(0.975, n_samples - 1)
        ci_str = f"[{delta_mean - ci_half:.4f}, {delta_mean + ci_half:.4f}]"
    else:
        ci_str = "N/A"

    report = []
    report.append("# GraphLB vs CacheBlend Fixed-Budget (15%) Comparative Report\n")
    report.append("This report compares CacheBlend with graphlb_residual_boundary_v1 at a constant 15% budget.\n")

    report.append("## 1. Error Mass Captured Statistics\n")
    report.append("| Metric | CacheBlend (15%) | GraphLB (15%) | Difference ($\\Delta$) | 95% CI of $\\Delta$ |")
    report.append("| :--- | :---: | :---: | :---: | :---: |")
    report.append(f"| **Mean Teacher Error Mass Captured** | {cb_mean:.4f} | {glb_mean:.4f} | {delta_mean:+.4f} | {ci_str} |")
    report.append(f"| **Std Dev of Error Mass Captured** | {np.std(cb_masses, ddof=1):.4f} | {np.std(glb_masses, ddof=1):.4f} | {delta_std:.4f} | - |")

    # Compare quality metrics against teacher reference
    cycles_to_compare = [
        (2, "ORIGINAL"),
        (2, "REORDERED"),
        (2, "INSERTED"),
        (2, "DELETED"),
        (2, "REORDERED_AGAIN"),
        (3, "ORIGINAL"),
        (3, "REORDERED"),
        (3, "INSERTED"),
        (3, "DELETED"),
        (3, "REORDERED_AGAIN"),
    ]

    report.append("\n## 2. Downstream Output Similarity to Teacher (Full Prefill)\n")
    report.append("| Cycle | Label | Policy | Generated Text | Exact Match (EM) | Jaccard Sim | Edit Distance |")
    report.append("| :---: | :--- | :--- | :--- | :---: | :---: | :---: |")

    for cycle, label in cycles_to_compare:
        key = (cycle, label)
        ref = teacher_metrics.get(label)
        if not ref:
            continue

        ref_tokens = ref["token_ids"]

        # CacheBlend
        if key in cb_metrics:
            cb_data = cb_metrics[key]
            cb_tokens = cb_data["token_ids"]
            cb_em = 1.0 if cb_tokens == ref_tokens else 0.0
            cb_jac = jaccard_similarity(cb_tokens, ref_tokens)
            cb_edit = edit_distance(cb_tokens, ref_tokens)
            report.append(f"| {cycle} | {label} | CacheBlend | `{cb_data['output']!r}` | {cb_em:.1f} | {cb_jac:.4f} | {cb_edit} |")

        # GraphLB
        if key in glb_metrics:
            glb_data = glb_metrics[key]
            glb_tokens = glb_data["token_ids"]
            glb_em = 1.0 if glb_tokens == ref_tokens else 0.0
            glb_jac = jaccard_similarity(glb_tokens, ref_tokens)
            glb_edit = edit_distance(glb_tokens, ref_tokens)
            report.append(f"| {cycle} | {label} | GraphLB | `{glb_data['output']!r}` | {glb_em:.1f} | {glb_jac:.4f} | {glb_edit} |")

    # Latency & TTFT comparison
    report.append("\n## 3. Latency & TTFT Comparison per Cycle\n")
    report.append("| Cycle | Label | Metric | CacheBlend (15%) | GraphLB (15%) | Speedup / Diff |")
    report.append("| :---: | :--- | :--- | :---: | :---: | :---: |")

    for cycle, label in cycles_to_compare:
        key = (cycle, label)
        if key in cb_metrics and key in glb_metrics:
            cb_ttft = cb_metrics[key]["ttft"]
            glb_ttft = glb_metrics[key]["ttft"]
            diff_ttft = glb_ttft - cb_ttft

            cb_lat = cb_metrics[key]["latency"]
            glb_lat = glb_metrics[key]["latency"]
            diff_lat = glb_lat - cb_lat

            report.append(f"| {cycle} | {label} | TTFT (s) | {cb_ttft:.4f} | {glb_ttft:.4f} | {diff_ttft:+.4f} s |")
            report.append(f"| {cycle} | {label} | Latency (s) | {cb_lat:.4f} | {glb_lat:.4f} | {diff_lat:+.4f} s |")

    report_content = "\n".join(report)
    print(report_content)

    out_path = Path("outputs/graphlb_cacheblend/comparison_report_v2.md")
    out_path.write_text(report_content, encoding="utf-8")
    print(f"\nSaved comparison report to {out_path}")

if __name__ == "__main__":
    main()
