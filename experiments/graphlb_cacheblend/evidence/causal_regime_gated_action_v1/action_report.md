# Regime-gated action test

Policy A freezes the set. Policy B applies the prior ungated causal swap. Policy C gates action by transition regime and uses a topology-only candidate rule.

| Transition | Regime | Baseline edit | Ungated dE | Gated action | Gated dE |
|---|---|---:|---:|---|---:|
| reordered | fragile | 0.8750 | -0.8750 | freeze | +0.0000 |
| deleted | fragile | 0.4375 | -0.3125 | freeze | +0.0000 |
| inserted | reconfigurable | 0.0625 | +0.0000 | topology_swap | +0.0000 |
| contradictory_insertion | degenerate_recovery | 0.5625 | +0.0000 | add_recovery | +0.0000 |
| semantic_replacement | degenerate_recovery | 0.0000 | n/a | add_recovery | +0.0000 |
| return_to_prior | degenerate_recovery | 0.0000 | n/a | add_recovery | +0.0000 |
| multiple_simultaneous_edits | reconfigurable | 0.7500 | +0.0000 | topology_swap | +0.0000 |

## Pooled deltas vs freeze

| Policy | Jaccard delta mean [95% CI] | Edit delta mean [95% CI] |
|---|---:|---:|
| Ungated causal | -0.1992 [-0.5625, +0.0042] | -0.2375 [-0.5875, +0.0000] |
| Regime-gated | +0.0126 [+0.0000, +0.0379] | +0.0000 [+0.0000, +0.0000] |

The gated policy is an experiment, not a deployment rule. Candidate selection uses topology features only and does not use measured output quality.
