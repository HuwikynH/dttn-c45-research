# T3 — scale-up (500k flows per seed; CICIoT2023 63-file pool of 250,000 unique flows per class; seeds 6–8)

Design `docs/PROJECT_MEMORY.md` section 11d (commit `9c83e41`). Full-batch training, GPU kNN. Edge injection cross / cross_near 5%, attack seed 11.
Caveats: best epoch ≈ 296–299 of max 300 for most models → not converged at this scale (more epochs needed); runs were hit by GPU
memory pressure from another user's vLLM service (see log). 500k: GAT is missing (out of GPU memory, three attempts); 499,956 flows
after the loader dropped 44 rows that became identical after CSV round-trip.
Suggested chart (team draws): attacked accuracy under cross 5% vs dataset size (10k from T2/paper, 200k, 500k) per model.
