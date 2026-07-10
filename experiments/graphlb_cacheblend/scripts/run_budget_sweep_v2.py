"""
Budget Sweep: graphlb_residual_boundary_v1 (lambda=0.859)

Verifies whether B=0.15 remains the optimal budget under the
frozen selector policy.
"""
import subprocess
import os
import json
import shutil
import numpy as np
from pathlib import Path

LMCACHE_ROOT = Path.home() / "work/lmcache-graphlb/LMCache-cu130"
SHADOW_LOGS = LMCACHE_ROOT / "outputs/graphlb_cacheblend/shadow_logs"
ACTIVATE = str(LMCACHE_ROOT / "experiments/graphlb_cacheblend/activate_laptop_env.sh")
BASELINE_SCRIPT = str(LMCACHE_ROOT / "experiments/graphlb_cacheblend/scripts/laptop_fixed_ratio_baseline.py")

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

def run_benchmark(budget, metrics_file):
    if SHADOW_LOGS.exists():
        shutil.rmtree(SHADOW_LOGS)
    SHADOW_LOGS.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["USE_GRAPHLB"] = "1"
    env["GRAPHLB_FIXED_BUDGET"] = str(budget)
    # graphlb_residual_boundary_v1: S_i = λ·R̂ + (1−λ)·(1−ρ̂)
    env["GRAPHLB_LAMBDA"] = "0.859"
    env["REPEAT_COUNT"] = "8"

    cmd = (
        f"source {ACTIVATE} wsl-cu130-runtime && "
        f"python {BASELINE_SCRIPT} "
        f"--mode cacheblend --ratio {budget} --cycles 3 "
        f"--metrics-jsonl {metrics_file}"
    )

    subprocess.run(
        cmd, shell=True, env=env, executable="/bin/bash",
        cwd=str(LMCACHE_ROOT),
        capture_output=True, text=True
    )

def main():
    # Load teacher reference
    teacher_metrics = {}
    for line in open("/tmp/teacher_reference.jsonl"):
        d = json.loads(line)
        teacher_metrics[d["label"]] = d["output_token_ids"]

    budgets = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    results = {}

    for budget in budgets:
        metrics_file = f"/tmp/graphlb_v1_B{budget}.jsonl"
        print(f"--- Running B={budget} (graphlb_residual_boundary_v1, λ=0.859) ---")
        run_benchmark(budget, metrics_file)

        ttfts = []
        latencies = []
        ems = []
        jaccards = []
        edits = []
        outputs = {}

        for line in open(metrics_file):
            d = json.loads(line)
            if d["cycle"] < 2:
                continue
            ttfts.append(d["ttft_seconds"])
            latencies.append(d["total_request_seconds"])

            ref = teacher_metrics.get(d["label"], [])
            tokens = d["output_token_ids"]
            ems.append(1.0 if tokens == ref else 0.0)
            jaccards.append(jaccard_similarity(tokens, ref))
            edits.append(edit_distance(tokens, ref))

            if d["cycle"] == 2 and d["label"] not in outputs:
                outputs[d["label"]] = d["generated_output"]

        results[budget] = {
            "mean_ttft": np.mean(ttfts),
            "mean_latency": np.mean(latencies),
            "mean_em": np.mean(ems),
            "mean_jaccard": np.mean(jaccards),
            "mean_edit": np.mean(edits),
            "outputs": outputs,
        }

    # Report
    report = []
    report.append("# Budget Sweep: graphlb_residual_boundary_v1 (λ=0.859)\n")
    report.append("## Results\n")
    report.append("| Budget (B) | Mean Jaccard | Mean EM | Mean Edit Dist | Mean TTFT (s) | Mean Latency (s) |")
    report.append("| :---: | :---: | :---: | :---: | :---: | :---: |")

    for b in budgets:
        r = results[b]
        report.append(
            f"| {b:.2f} | {r['mean_jaccard']:.4f} | {r['mean_em']:.2f} | "
            f"{r['mean_edit']:.1f} | {r['mean_ttft']:.4f} | {r['mean_latency']:.4f} |"
        )

    report.append("\n## Downstream Outputs (Cycle 2)\n")
    report.append("| Budget | REORDERED | REORDERED_AGAIN | DELETED |")
    report.append("| :---: | :--- | :--- | :--- |")

    for b in budgets:
        o = results[b]["outputs"]
        reord = o.get("REORDERED", "")[:50]
        reord2 = o.get("REORDERED_AGAIN", "")[:50]
        dele = o.get("DELETED", "")[:50]
        report.append(f"| {b:.2f} | `{reord}` | `{reord2}` | `{dele}` |")

    # Comparison with previous sweep (α=1.0, original coherence)
    report.append("\n## Comparison: Frozen Policy vs Pure Residual (old α=1.0)\n")
    report.append("| Budget | graphlb_residual_boundary_v1 Jaccard | Previous (α=1.0) Jaccard | Δ |")
    report.append("| :---: | :---: | :---: | :---: |")

    prev = {0.05: 0.0945, 0.10: 0.0881, 0.15: 0.2189, 0.20: 0.0848, 0.30: 0.0230}
    for b in budgets:
        new_j = results[b]["mean_jaccard"]
        old_j = prev.get(b, None)
        if old_j is not None:
            delta = new_j - old_j
            report.append(f"| {b:.2f} | {new_j:.4f} | {old_j:.4f} | {delta:+.4f} |")
        else:
            report.append(f"| {b:.2f} | {new_j:.4f} | — | — |")

    report_text = "\n".join(report)
    print(report_text)
    Path("/tmp/budget_sweep_graphlb_v1.md").write_text(report_text, encoding="utf-8")
    print(f"\nSaved to /tmp/budget_sweep_graphlb_v1.md")

if __name__ == "__main__":
    main()
