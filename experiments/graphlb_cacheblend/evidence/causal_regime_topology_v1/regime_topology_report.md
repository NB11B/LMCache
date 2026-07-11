# Regime-conditioned topology analysis

Offline interpretation of the 30 completed pairwise swaps. No new model runs were launched and no controller was changed.

## Regime definitions

| Regime | Transitions | n | Mean Gamma edit |
|---|---|---:|---:|
| contradictory | contradictory_insertion | 6 | +0.0000 |
| fragile | deleted, reordered | 12 | -0.6823 |
| reconfigurable | inserted, multiple_simultaneous_edits | 12 | +0.0208 |

## Within-regime Spearman correlations

| Regime | Feature | Gamma Jaccard | Gamma edit |
|---|---|---:|---:|
| contradictory | delta_laplacian_energy | None | None |
| contradictory | delta_neighbor_support | None | None |
| contradictory | graph_distance | None | None |
| contradictory | delta_max_gap | None | None |
| contradictory | residual_difference | None | None |
| fragile | delta_laplacian_energy | 0.4320600186217873 | 0.43829947542201164 |
| fragile | delta_neighbor_support | -0.2917192447981966 | -0.2030905986149808 |
| fragile | graph_distance | -0.3890869190644532 | -0.6840376422484066 |
| fragile | delta_max_gap | -0.10832866510371254 | -0.02930481571492776 |
| fragile | residual_difference | -0.5659129624198992 | -0.5170334471824851 |
| reconfigurable | delta_laplacian_energy | -0.658504607868518 | 0.17407765595569785 |
| reconfigurable | delta_neighbor_support | 0.5376667608497979 | 0.0 |
| reconfigurable | graph_distance | -0.17398236864304056 | 0.48292395643950015 |
| reconfigurable | delta_max_gap | -0.2059797704891187 | 0.351839597706834 |
| reconfigurable | residual_difference | -0.1809341712615245 | -0.21835657337057335 |

## Small interaction model

Formula: `Gamma_edit ~ d_laplacian + d_neighbor + graph_distance + regime + d_laplacian*regime + d_neighbor*regime`

In-sample R2: `0.828225583128738`; RMSE: `0.1881868966073233`; rank: `9`; condition number: `932018426085533568.00`.

| Coefficient | Estimate |
|---|---:|
| intercept | -0.288809 |
| delta_laplacian_energy | +0.491459 |
| delta_neighbor_support | +2.573862 |
| graph_distance | -0.035433 |
| regime_reconfigurable | +0.761250 |
| regime_contradictory | +0.761250 |
| delta_laplacian_x_reconfigurable | +0.037659 |
| delta_laplacian_x_contradictory | +0.073522 |
| delta_neighbor_x_reconfigurable | -0.194023 |
| delta_neighbor_x_contradictory | -0.014704 |

This model is descriptive only. The sample is small, transition-conditioned, and selected-set conditioned; coefficients are not deployment rules.
