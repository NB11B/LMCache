# Regime-conditioned action scorer v2

Offline replay only. The v1 regime gate remains authoritative: fragile regimes freeze, reconfigurable regimes may score safe swaps, and recovery regimes use add-only actions.

## Scoring rule

`safe_action_score = state_gain_proxy - 0.75 * topology_cost - 0.25 * uncertainty_proxy`

The score uses normalized opportunity and topology features only. It does not use measured Gamma or output quality.

| Transition | Regime | Action | Remove | Add | Score | Gamma edit |
|---|---|---|---:|---:|---:|---:|
| reordered | fragile | freeze | n/a | n/a | +0.0000 | +0.0000 |
| deleted | fragile | freeze | n/a | n/a | +0.0000 | +0.0000 |
| inserted | reconfigurable | scored_topology_swap | 23 | 6 | +0.8025 | +0.0000 |
| multiple_simultaneous_edits | reconfigurable | scored_topology_swap | 9 | 29 | +0.9100 | +0.0000 |
| contradictory_insertion | degenerate_recovery | add_recovery | n/a | 6 | +0.8161 | +0.0000 |
| semantic_replacement | degenerate_recovery | add_recovery | n/a | 6 | +0.8161 | +0.0000 |
| return_to_prior | degenerate_recovery | add_recovery | n/a | 34 | +0.8895 | +0.0000 |

## Reconfigurable replay comparison

| Transition | v1 gated Gamma edit | v2 scored Gamma edit | v2 minus v1 |
|---|---:|---:|---:|
| inserted | +0.0000 | +0.0000 | +0.0000 |
| multiple_simultaneous_edits | +0.0000 | +0.0000 | +0.0000 |

This replay is not a prospective quality claim. The sample is small and the action score is a fixed safety-oriented proxy, not a fitted Delta-Q predictor.
