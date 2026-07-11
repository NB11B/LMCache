# GraphLB causal topology analysis

Retrospective analysis of the 30 completed pairwise swaps. No new model runs were launched.

## Spearman correlation with Gamma

| Feature | Gamma Jaccard | Gamma edit |
|---|---:|---:|
| graph_distance | 0.22218080310772287 | 0.2496297077518452 |
| token_distance | 0.22218080310772287 | 0.2496297077518452 |
| neighborhood_similarity | -0.09959003492212329 | -0.25335585485476586 |
| selected_neighbor_count_difference | 0.09959003492212329 | 0.25335585485476586 |
| delta_components | 0.09959003492212329 | 0.25335585485476586 |
| delta_boundary_coverage | None | None |
| delta_max_gap | 0.0060554697173707765 | 0.09716782137824165 |
| delta_neighbor_support | -0.18521667649482962 | -0.2999549050795873 |
| delta_laplacian_energy | 0.20963914029615294 | 0.36651597461784485 |
| residual_difference | -0.0009400935600287141 | -0.01535650436847931 |
| coherence_difference | 0.01762675425053839 | 0.22883708968766708 |
| pressure_difference | -0.04624394718573863 | 0.0249562301858551 |

## Transition means

| Transition | Pairs | Mean Gamma J | Mean Gamma E | Mean d components | Mean d max gap | Mean d Laplacian |
|---|---:|---:|---:|---:|---:|---:|
| reordered | 6 | -0.8703 | -0.8438 | +0.5000 | -1.6667 | +0.6667 |
| deleted | 6 | -0.1792 | -0.5208 | +0.5000 | -5.1667 | +1.0000 |
| inserted | 6 | +0.0333 | +0.0000 | +0.5000 | -6.0000 | +1.0000 |
| contradictory_insertion | 6 | +0.0000 | +0.0000 | +0.5000 | -6.0000 | +1.0000 |
| multiple_simultaneous_edits | 6 | +0.0556 | +0.0417 | +1.0000 | +20.8333 | +2.0000 |

## Extreme interactions

| Kind | Transition | Remove | Add | Gamma edit | Graph distance | d components | d max gap | d Laplacian |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Most beneficial | multiple_simultaneous_edits | 8 | 33 | +0.2500 | 25 | +1 | +22 | +2 |
| Most harmful | reordered | 38 | 62 | -1.7500 | 24 | +1 | +0 | +1 |
