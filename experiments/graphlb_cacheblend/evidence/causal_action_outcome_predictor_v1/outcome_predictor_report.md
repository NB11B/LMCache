# Learned action outcome predictor v1

This is leave-one-transition-out evaluation of a bootstrap ridge ensemble over the 30 observed swap actions. The gate remains authoritative: only reconfigurable regimes may execute a predicted-positive swap.

## Model and selective policy

Ridge alpha: `4.0`; bootstrap models: `128`; action threshold: `0.05`; maximum uncertainty: `0.15`.

A held-out transition executes its highest-scoring candidate only when the predicted Delta-Q exceeds the threshold and bootstrap uncertainty is below the limit. Otherwise it freezes.

## Leave-one-transition-out decisions

| Held transition | Regime | Decision | Predicted dQ | Uncertainty | Realized Gamma edit |
|---|---|---|---:|---:|---:|
| contradictory_insertion | degenerate_recovery | freeze_by_gate | n/a | n/a | +0.0000 |
| deleted | fragile | freeze_by_gate | n/a | n/a | +0.0000 |
| inserted | reconfigurable | execute_swap | +0.0616 | 0.1089 | +0.0000 |
| multiple_simultaneous_edits | reconfigurable | freeze_by_threshold | -0.4079 | 0.6497 | +0.0000 |
| reordered | fragile | freeze_by_gate | n/a | n/a | +0.0000 |

## Selective-policy metrics

| Metric | Value |
|---|---:|
| Beneficial-action precision | 0.0 |
| Harmful false-positive rate | 0.0 |
| Harmful rate among executed actions | 0.0 |
| Abstention rate | 0.8 |
| Mean realized Gamma edit | +0.0000 |
| Worst-case realized Gamma edit | +0.0000 |
| Candidate prediction RMSE | 0.4984 |
| Candidate prediction Spearman | -0.1162289897138223 |

Add-only recovery actions are not included in the learned swap dataset because their candidate-level labels are not yet available. This is an outcome-prediction prototype, not a deployment recommendation.
