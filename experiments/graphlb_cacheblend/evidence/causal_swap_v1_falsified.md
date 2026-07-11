# causal_swap_v1 falsification

The first budget-neutral causal-swap heuristic is preserved as falsified.

It independently combined a low-necessity selected block with a high-opportunity omitted block. Across five valid transitions, causal swaps did not outperform deterministic random swaps; pooled mean deltas were -0.1992 Jaccard and -0.2375 normalized edit similarity for causal swaps, versus -0.1661 and -0.1750 for random swaps.

The result does not justify tuning the heuristic on the same five transitions. The follow-up pairwise interaction map instead measures the non-additive term:

    Gamma(i, j) = delta_q_swap + delta_q_remove + delta_q_add

This checkpoint therefore records the additive prospective swap controller as falsified and motivates configuration-aware, graph-relative interaction analysis.
