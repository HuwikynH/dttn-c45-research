# Table 1 (datasets)

| | CICIoT2023 | UNSW-NB15 |
|---|---|---|
| Source files | 63 merged CSVs | official training + testing CSVs |
| Records (benign / attack) | 45,019,243 (1,051,373 / 43,967,870) | 257,673 (93,000 / 164,673) |
| Distinct feature vectors | 20,570,598 (54.3% duplicates) | duplicates: 42.6% (train), 34.6% (test); 10.5% of test vectors also in train |
| Labels | 34 (benign + 33 attacks) | 10 (Normal + 9 attack categories) |
| Numeric features used | 39 | 39 (id, label dropped; proto/service/state not used) |
| Sampling per seed | 5,000 per class from a 100,000-row deduplicated pool | 4,250 per class from training file, 750 per class from testing file |
| Train / validation / test per seed | 7,000 / 1,500 / 1,500 (random, stratified) | 7,000 / 1,500 (from training file) / 1,500 (testing file) |
| Seeds | 6, 7, 8, 9, 10 | 6, 7, 8, 9, 10 |

# Table 2 (setup)

| | Value |
|---|---|
| Graph | each flow linked to its 11 nearest neighbours (config neighbors = 10; sklearn excludes the query point), euclidean distance on min-max scaled features (fit on train); symmetrised; built per split |
| Width | 128 for MLP and GraphSAGE; GAT variants 64 x 2 heads |
| Training | Adam, lr 0.003, weight decay 0.0001, dropout 0.2, full batch, max 300 epochs, early stopping patience 20 on validation loss |
| DGSA-GAT | gamma = 1, beta_min = 0.5 (fixed a priori); tau = median training-edge length |
| Attacks | edge injection on the test graph: add, cross, cross_near; budgets 1%, 5%, 10% of edges; attack seeds 11, 12, 13 |
