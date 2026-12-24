# T2 — defences (CICIoT2023 63-file pool, 10,000 flows per seed, seeds 6–10)

Source `artifacts/t2_defences_20261015_2159` (commit `49d3d9f`, design `docs/PROJECT_MEMORY.md` section 11b).
`clean_per_seed.csv`: clean metrics and training time per model × seed. `attacks_per_record.csv`: one row per model × seed × attack,
`evaluation` = `attacks` (edge injection), `attacks_purify` (edge injection with test edges longer than the training q99 removed),
`linf` (relaxed L-inf feature PGD; `mode` = linf_fixed / linf_rebuild, `budget_fraction` = epsilon).

Suggested tables/charts (team draws): (1) induced error under cross / cross_near 5% and 10% per defence, with and without purification;
(2) evasion under L-inf PGD (epsilon 0.1, 0.25) per defence; (3) clean macro-F1 and training time per defence (cost);
(4) attention change (l2_node_js) under L-inf PGD for the defended models — predictions protected, explanations still move.
