# GraphLB causal swap report

Budget-neutral swaps keep the frozen selector and B=0.20 budget fixed.
The intact arm is the no-swap control; random and causal arms each replace one selected block with one omitted block.

| Transition | Baseline | Intact Jaccard | Intact edit | Random dJ | Random dE | Causal dJ | Causal dE |
|---|---|---:|---:|---:|---:|---:|---:|
| reordered | valid_causal_baseline | 0.9375 | 0.8750 | -0.6975 | -0.5625 | -0.9375 | -0.8750 |
| deleted | valid_causal_baseline | 0.4375 | 0.4375 | -0.1332 | -0.3125 | -0.0691 | -0.3125 |
| inserted | valid_causal_baseline | 0.2000 | 0.0625 | +0.0000 | +0.0000 | +0.0105 | +0.0000 |
| contradictory_insertion | valid_causal_baseline | 0.4545 | 0.5625 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| semantic_replacement | degenerate_baseline | 0.0000 | 0.0000 | n/a | n/a | n/a | n/a |
| return_to_prior | degenerate_baseline | 0.0000 | 0.0000 | n/a | n/a | n/a | n/a |
| multiple_simultaneous_edits | valid_causal_baseline | 0.6667 | 0.7500 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |

## Pooled bootstrap mean CI

| Arm | Jaccard delta | Edit similarity delta |
|---|---:|---:|
| Random | -0.1661 [-0.4185, 0.0000] | -0.1750 [-0.4000, 0.0000] |
| Causal | -0.1992 [-0.5628, 0.0042] | -0.2375 [-0.5875, 0.0000] |

Transitions completed: reordered, deleted, inserted, contradictory_insertion, semantic_replacement, return_to_prior, multiple_simultaneous_edits
