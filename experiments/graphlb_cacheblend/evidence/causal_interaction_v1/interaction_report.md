# GraphLB pairwise interaction map

This experiment preserves the frozen graphlb_residual_boundary_v1 selector and B=0.20 budget.
For each valid transition, it tests the 2 lowest-necessity selected blocks against the 3 highest-opportunity omitted blocks.

| Transition | Pairs | Mean swap dJ | Mean swap dE | Mean Gamma J | Mean Gamma E |
|---|---:|---:|---:|---:|---:|
| reordered | 6 | -0.6190 | -0.5833 | -0.8703 | -0.8438 |
| deleted | 6 | -0.0674 | -0.2083 | -0.1792 | -0.5208 |
| inserted | 6 | +0.0333 | +0.0000 | +0.0333 | +0.0000 |
| contradictory_insertion | 6 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| semantic_replacement | 0 | +0.0000 | +0.0000 | n/a | n/a |
| return_to_prior | 0 | +0.0000 | +0.0000 | n/a | n/a |
| multiple_simultaneous_edits | 6 | +0.0556 | +0.0417 | +0.0556 | +0.0417 |

## Pooled bootstrap mean CI

| Measure | Mean [95% CI] |
|---|---:|
| Swap Jaccard delta | -0.1195 [-0.2400, -0.0110] |
| Swap edit delta | -0.1500 [-0.2667, -0.0521] |
| Gamma Jaccard | -0.1921 [-0.3589, -0.0470] |
| Gamma edit | -0.2646 [-0.4459, -0.1146] |

Completed pairs: 30
Transitions with complete marginal decomposition: 30
