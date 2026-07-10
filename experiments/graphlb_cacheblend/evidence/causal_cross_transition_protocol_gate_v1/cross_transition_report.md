# Cross-Transition Causal Leverage Map

- Policy: `graphlb_residual_boundary_v1`
- Lambda: `0.859`
- Budget: `0.2`
- Transitions completed: `['reordered', 'deleted', 'inserted', 'contradictory_insertion', 'semantic_replacement', 'return_to_prior', 'multiple_simultaneous_edits']`

| Transition | Intact Jaccard | LOO tested | Add tested | Essential | Redundant | Missed | Correctly omitted |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reordered | 0.9375 | 1 | 1 | 1 | 0 | 0 | 0 |
| deleted | 0.4375 | 1 | 1 | 0 | 1 | 0 | 0 |
| inserted | 0.2000 | 1 | 1 | 0 | 0 | 0 | 1 |
| contradictory_insertion | 0.4545 | 1 | 1 | 1 | 0 | 1 | 0 |
| semantic_replacement | 0.0000 | 1 | 1 | 0 | 1 | 0 | 1 |
| return_to_prior | 0.0000 | 1 | 1 | 0 | 1 | 0 | 1 |
| multiple_simultaneous_edits | 0.6667 | 1 | 1 | 0 | 1 | 0 | 0 |

## Pooled Leave-One-Out Correlations

| Predictor | n | Spearman | p-value |
| :--- | ---: | ---: | ---: |
| teacher_error | 7 | -0.1431 | 0.7595 |
| residual_rank | 7 | N/A | N/A |
| coherence_rank | 7 | -0.4615 | 0.2972 |
| inverted_coherence_rank | 7 | +0.4615 | 0.2972 |
| graphlb_score | 7 | +0.4615 | 0.2972 |
| curvature | 7 | -0.2118 | 0.6484 |
| entropy | 7 | +0.3067 | 0.5035 |
| pressure | 7 | +0.1431 | 0.7595 |
| recursive_pressure | 7 | +0.1431 | 0.7595 |
| boundary_distance_tokens | 7 | N/A | N/A |

## Pooled Add-One-In Correlations

| Predictor | n | Spearman | p-value |
| :--- | ---: | ---: | ---: |
| teacher_error | 7 | +0.5865 | 0.1663 |
| residual_rank | 7 | +0.1870 | 0.6881 |
| coherence_rank | 7 | -0.1870 | 0.6881 |
| inverted_coherence_rank | 7 | +0.1870 | 0.6881 |
| graphlb_score | 7 | +0.1870 | 0.6881 |
| curvature | 7 | N/A | N/A |
| entropy | 7 | -0.0099 | 0.9831 |
| pressure | 7 | +0.3082 | 0.5013 |
| recursive_pressure | 7 | +0.3082 | 0.5013 |
| boundary_distance_tokens | 7 | -0.2060 | 0.6577 |
