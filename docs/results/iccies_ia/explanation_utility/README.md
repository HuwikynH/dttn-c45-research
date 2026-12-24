# Clean-graph key equivalence and neighbour family purity

Computed under the final R12 data protocol, using seeds 6--10. R12 retained aggregate metrics but not checkpoints or per-node attention, so this supplement reconstructs IA-DGSA-GAT and MLP+kNN(z) on CPU with the same configurations and seeds. No other models were refit.

Key-equivalence classes group test flows with identical invariant-key vectors after rounding to 9 decimals, matching the R16 diagnostic. Family purity is the average share of each attack flow’s three highest-attention neighbours whose raw attack-family label matches that query. Self-attention is excluded.

The random same-key comparator applies only when a query has at least three other test flows with the same key. Its expected purity is the exact finite-population same-family share among those peers. Model purity is also calculated on this eligible subset, and the eligible share is reported as coverage.

`per_seed.csv` gives seed-level metrics; `summary.csv` gives means and sample standard deviations across five seeds, including the number of key-equivalence classes and singleton classes. The IA clean macro-F1 rerun matches archived R12 results on CICIoT2023 and differs by at most 0.42 percentage points on UNSW-NB15. Because final checkpoints were not retained, these are CPU reconstructions, not measurements from the exact final weights. All purity results are descriptive and do not establish causal faithfulness.
