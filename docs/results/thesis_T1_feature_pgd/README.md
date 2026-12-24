# T1 — white-box PGD on valid flow features + kNN rebuild (CICIoT2023, 63-file pool, seeds 6–10)

Source: `artifacts/all_ciciot_20261015_1426/<model>/feature_pgd/` (commit `cbbc3ca`). Design: `docs/PROJECT_MEMORY.md` section 11a.

- `per_seed.csv`: one row per model × seed × graph (`pgd_fixed` / `pgd_rebuild`) × epsilon, with counts (n_evaded / n_detected_clean, n_benign_to_attack / n_benign_correct_clean).
- `summary.csv`: mean and std over the 5 seeds.

Suggested charts (to be drawn by the team):
1. Evasion rate vs epsilon (0.1, 0.5, 1.0), one line per model, panels = fixed graph / rebuilt kNN graph. Values are all ≤ 0.7%; a table may be clearer than a chart.
2. Attention change (`l2_node_js_mean`) vs epsilon for the attention models (GAT, SA-GAT, DG-GAT, DGSA-GAT), fixed vs rebuilt graph — shows explanations moving while predictions barely change.
3. Optional bar: `edges_changed_fraction` with kNN rebuild (≈ 3%, 12%, 19% at epsilon 0.1, 0.5, 1.0).

Exploratory sanity check (seed 6, not pre-registered): epsilon 5 and 20 still give ≤ 3.1% evasion, while an unconstrained L∞ = 0.25 attack on all 39 min-max features evades 100% (MLP, GAT) and 93.4% (DGSA-GAT) → the attack works; the valid-edit constraint is what blocks evasion.
