# Cross-Transition Causal Leverage Map

- Policy: `graphlb_residual_boundary_v1`
- Lambda: `0.859`
- Budget: `0.2`
- Transitions completed: `['reordered', 'deleted', 'inserted', 'contradictory_insertion', 'semantic_replacement', 'return_to_prior', 'multiple_simultaneous_edits']`

| Transition | Validity | Intact Jaccard | Intact edit | LOO tested | Add tested | Essential | Redundant | Harmful remove | Missed | Correctly omitted | Harmful add |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reordered | valid_causal_baseline | 0.9375 | 0.8750 | 12 | 15 | 9 | 3 | 0 | 0 | 0 | 15 |
| deleted | valid_causal_baseline | 0.4375 | 0.4375 | 6 | 16 | 3 | 3 | 0 | 0 | 1 | 15 |
| inserted | valid_causal_baseline | 0.2000 | 0.0625 | 5 | 17 | 0 | 4 | 1 | 0 | 16 | 1 |
| contradictory_insertion | valid_causal_baseline | 0.4545 | 0.5625 | 5 | 17 | 1 | 4 | 0 | 1 | 16 | 0 |
| semantic_replacement | degenerate_baseline | 0.0000 | 0.0000 | 0 | 17 | 0 | 0 | 0 | 0 | 17 | 0 |
| return_to_prior | degenerate_baseline | 0.0000 | 0.0000 | 0 | 14 | 0 | 0 | 0 | 0 | 14 | 0 |
| multiple_simultaneous_edits | valid_causal_baseline | 0.6667 | 0.7500 | 7 | 14 | 0 | 6 | 1 | 0 | 12 | 2 |

## Mean Delta Quality Confidence Intervals

| Scope | Metric | Mean | 95% bootstrap low | 95% bootstrap high |
| :--- | :--- | ---: | ---: | ---: |
| reordered remove | Jaccard | +0.3640 | +0.2015 | +0.5409 |
| reordered remove | Edit | +0.3698 | +0.1927 | +0.5469 |
| reordered add | Jaccard | -0.5530 | -0.6720 | -0.4332 |
| reordered add | Edit | -0.6208 | -0.7625 | -0.4792 |
| deleted remove | Jaccard | +0.1452 | +0.0047 | +0.2910 |
| deleted remove | Edit | +0.1875 | +0.0417 | +0.3333 |
| deleted add | Jaccard | -0.1547 | -0.2074 | -0.1125 |
| deleted add | Edit | -0.3047 | -0.3398 | -0.2578 |
| inserted remove | Jaccard | -0.1418 | -0.4255 | +0.0000 |
| inserted remove | Edit | -0.0875 | -0.2625 | +0.0000 |
| inserted add | Jaccard | +0.0001 | -0.0017 | +0.0019 |
| inserted add | Edit | -0.0037 | -0.0110 | +0.0000 |
| contradictory_insertion remove | Jaccard | +0.0448 | +0.0000 | +0.1343 |
| contradictory_insertion remove | Edit | +0.0875 | +0.0000 | +0.2625 |
| contradictory_insertion add | Jaccard | +0.0190 | +0.0000 | +0.0570 |
| contradictory_insertion add | Edit | +0.0147 | +0.0000 | +0.0441 |
| semantic_replacement add | Jaccard | +0.0000 | +0.0000 | +0.0000 |
| semantic_replacement add | Edit | +0.0000 | +0.0000 | +0.0000 |
| return_to_prior add | Jaccard | +0.0000 | +0.0000 | +0.0000 |
| return_to_prior add | Edit | +0.0000 | +0.0000 | +0.0000 |
| multiple_simultaneous_edits remove | Jaccard | -0.0476 | -0.1429 | +0.0000 |
| multiple_simultaneous_edits remove | Edit | -0.0357 | -0.1071 | +0.0000 |
| multiple_simultaneous_edits add | Jaccard | -0.0850 | -0.2126 | +0.0000 |
| multiple_simultaneous_edits add | Edit | -0.0969 | -0.2423 | +0.0000 |
| pooled remove | Jaccard | +0.1263 | +0.0287 | +0.2283 |
| pooled remove | Edit | +0.1518 | +0.0661 | +0.2500 |
| pooled add | Jaccard | -0.1058 | -0.1520 | -0.0669 |
| pooled add | Edit | -0.1396 | -0.1897 | -0.0937 |

## Pooled Leave-One-Out Jaccard Correlations

| Predictor | n | Spearman | p-value |
| :--- | ---: | ---: | ---: |
| teacher_error | 35 | +0.5234 | 0.001252 |
| residual_rank | 35 | +0.2916 | 0.08916 |
| coherence_rank | 35 | +0.3976 | 0.01803 |
| inverted_coherence_rank | 35 | -0.3976 | 0.01803 |
| graphlb_score | 35 | -0.1792 | 0.3029 |
| curvature | 35 | N/A | N/A |
| entropy | 35 | -0.3742 | 0.02679 |
| pressure | 35 | +0.0042 | 0.9809 |
| recursive_pressure | 35 | -0.0252 | 0.8858 |
| boundary_distance_tokens | 35 | -0.5106 | 0.001724 |

## Pooled Leave-One-Out Edit Correlations

| Predictor | n | Spearman | p-value |
| :--- | ---: | ---: | ---: |
| teacher_error | 35 | +0.5510 | 0.0006028 |
| residual_rank | 35 | +0.3362 | 0.04831 |
| coherence_rank | 35 | +0.4128 | 0.01373 |
| inverted_coherence_rank | 35 | -0.4128 | 0.01373 |
| graphlb_score | 35 | -0.1424 | 0.4146 |
| curvature | 35 | N/A | N/A |
| entropy | 35 | -0.3729 | 0.02737 |
| pressure | 35 | +0.0481 | 0.7839 |
| recursive_pressure | 35 | +0.0282 | 0.8724 |
| boundary_distance_tokens | 35 | -0.5402 | 0.0008083 |

## Pooled Add-One-In Jaccard Correlations

| Predictor | n | Spearman | p-value |
| :--- | ---: | ---: | ---: |
| teacher_error | 110 | -0.3271 | 0.0004874 |
| residual_rank | 110 | +0.0934 | 0.3316 |
| coherence_rank | 110 | +0.0174 | 0.8569 |
| inverted_coherence_rank | 110 | -0.0174 | 0.8569 |
| graphlb_score | 110 | +0.1144 | 0.2342 |
| curvature | 110 | +0.2159 | 0.02352 |
| entropy | 110 | +0.2734 | 0.003847 |
| pressure | 110 | +0.3085 | 0.001043 |
| recursive_pressure | 110 | +0.3257 | 0.000517 |
| boundary_distance_tokens | 110 | +0.4036 | 1.231e-05 |

## Pooled Add-One-In Edit Correlations

| Predictor | n | Spearman | p-value |
| :--- | ---: | ---: | ---: |
| teacher_error | 110 | -0.2975 | 0.0016 |
| residual_rank | 110 | +0.1084 | 0.2595 |
| coherence_rank | 110 | +0.0256 | 0.7906 |
| inverted_coherence_rank | 110 | -0.0256 | 0.7906 |
| graphlb_score | 110 | +0.1299 | 0.1762 |
| curvature | 110 | +0.2255 | 0.01783 |
| entropy | 110 | +0.2440 | 0.0102 |
| pressure | 110 | +0.2987 | 0.001528 |
| recursive_pressure | 110 | +0.3019 | 0.00135 |
| boundary_distance_tokens | 110 | +0.4264 | 3.4e-06 |
