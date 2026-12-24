# Validation-calibrated FPR check: UNSW-NB15

Exploratory follow-up on seeds 6--10 for GAT + AT, GAT + AT + explanation regulariser, and IA-DGSA-GAT + AT. For each seed and model, the score threshold was selected using benign validation flows to target 5% FPR, then locked before test evaluation. No test labels were used to choose thresholds. This is a post hoc threshold analysis, not a pre-registered experiment.

Mean +/- sample standard deviation across five seeds (percent):

| Model | Validation FPR | Test FPR | Test recall | Test precision | Test macro-F1 | PGD evasion |
|---|---:|---:|---:|---:|---:|---:|
| GAT + AT | 4.93 +/- 0.00 | 10.53 +/- 4.11 | 66.05 +/- 10.91 | 86.63 +/- 2.91 | 77.29 +/- 4.20 | 74.39 +/- 28.10 |
| GAT + AT + reg. | 4.82 +/- 0.24 | 7.65 +/- 1.24 | 64.37 +/- 8.54 | 89.33 +/- 1.39 | 77.84 +/- 4.46 | 66.32 +/- 35.97 |
| IA-DGSA-GAT + AT | 4.90 +/- 0.06 | 9.92 +/- 1.41 | 65.25 +/- 3.93 | 86.81 +/- 1.65 | 77.30 +/- 2.09 | 35.94 +/- 23.15 |

Validation FPR is at or below the 5% target for every seed/model. The held-out test FPR is not fixed at 5%: it ranges from 7.2% to 15.1% across the evaluated seed/model pairs. Thus this estimates how a validation-calibrated operating threshold transfers to test; it is not a comparison at an exactly matched test FPR. The five-seed summaries are descriptive and do not establish operational superiority. The PGD attack uses 50 steps on `unsw_cons` editable features at epsilon 0.1; evasion is measured among flows detected before the attack.

See `per_seed.csv` for each threshold and seed-level metric, `summary.csv` for means and standard deviations, and `metadata.json` for the protocol.
