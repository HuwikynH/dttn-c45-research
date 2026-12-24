# T3b — 500k flows, longer training (max 1000 epochs, patience 50; seeds 6–8)

Source `artifacts/t3b_long_20261015_2249` (commit `130c58c`). All three models converged (early stopped; best epoch GAT ≈ 517, GraphSAGE ≈ 804, MLP ≈ 869).
DGSA-GAT was run separately after an out-of-memory failure: `artifacts/t3b_long_dgsa_20261015_2257` (commit `1d9ed2b`, code identical; best epoch 989 / 794 / 948 — seeds 6 and 8 reached the 1000-epoch cap).
Suggested chart (team draws): attacked accuracy under cross 5% vs dataset size (10k, 200k, 500k) per model.
