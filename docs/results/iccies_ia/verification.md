# Kiểm tra độc lập bằng chứng của bài IA-DGSA-GAT

Chạy lúc commit `de11e61`. Kết quả: **429/429 đạt**.

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| code: R12_final_ciciot ran lab.py 12c49da (commit ee5b70e) | đạt | same file as R12 |
| code: R12_final_unsw ran lab.py 12c49da (commit ee5b70e) | đạt | same file as R12 |
| code: R13a_scale200k_final ran lab.py 12c49da (commit 4dc2eba) | đạt | same file as R12 |
| code: R14_ablation_ciciot ran lab.py 12c49da (commit e3a3895) | đạt | same file as R12 |
| code: R14_ablation_unsw ran lab.py 12c49da (commit e3a3895) | đạt | same file as R12 |
| code: R14_ablation_ciciot_std ran lab.py 12c49da (commit e3a3895) | đạt | same file as R12 |
| code: R14_ablation_unsw_std ran lab.py 12c49da (commit e3a3895) | đạt | same file as R12 |
| data: sha256 data/processed/ciciot2023_pool_50k.csv | đạt | 696a532467d4ccc3 |
| data: sha256 data/processed/ciciot2023_pool_250k.csv | đạt | 293e805fa443784a |
| data: sha256 data/raw/UNSW_NB15_training-set.csv | đạt | bec7dd5ec88dc2a0 |
| data: sha256 data/raw/UNSW_NB15_testing-set.csv | đạt | 734fe6642edf758f |
| seeds: R12_final_ciciot = [6, 7, 8, 9, 10] | đạt | [6, 7, 8, 9, 10] |
| records: R12_final_ciciot equal per seed | đạt | {6: 162, 7: 162, 8: 162, 9: 162, 10: 162} |
| models: R12_final_ciciot same on every seed | đạt | dgsa, dgsa-skip, gat, gat-at, gat-at-expl, gat-jac, gat-jac-skip, gnnguard, gnnguard-skip, ia-nz-skip, ia-nz-skip-at, lipgat, mlp, sage |
| seeds: R12_final_unsw = [6, 7, 8, 9, 10] | đạt | [6, 7, 8, 9, 10] |
| records: R12_final_unsw equal per seed | đạt | {6: 162, 7: 162, 8: 162, 9: 162, 10: 162} |
| models: R12_final_unsw same on every seed | đạt | dgsa, dgsa-skip, gat, gat-at, gat-at-expl, gat-jac, gat-jac-skip, gnnguard, gnnguard-skip, ia-nz-skip, ia-nz-skip-at, lipgat, mlp, sage |
| seeds: R13a_scale200k_final = [6, 7, 8] | đạt | [6, 7, 8] |
| records: R13a_scale200k_final equal per seed | đạt | {6: 18, 7: 18, 8: 18} |
| models: R13a_scale200k_final same on every seed | đạt | dgsa, ia-nz-skip |
| seeds: R14_ablation_ciciot = [6, 7, 8, 9, 10] | đạt | [6, 7, 8, 9, 10] |
| records: R14_ablation_ciciot equal per seed | đạt | {6: 50, 7: 50, 8: 50, 9: 50, 10: 50} |
| models: R14_ablation_ciciot same on every seed | đạt | dgsa, dgsa-inv-nz, ia-gat-nz-skip, ia-nz, ia-nz-skip |
| seeds: R14_ablation_unsw = [6, 7, 8, 9, 10] | đạt | [6, 7, 8, 9, 10] |
| records: R14_ablation_unsw equal per seed | đạt | {6: 40, 7: 40, 8: 40, 9: 40, 10: 40} |
| models: R14_ablation_unsw same on every seed | đạt | dgsa, dgsa-inv-nz, ia-gat-nz-skip, ia-nz, ia-nz-skip |
| seeds: R14_ablation_ciciot_std = [6, 7, 8, 9, 10] | đạt | [6, 7, 8, 9, 10] |
| records: R14_ablation_ciciot_std equal per seed | đạt | {6: 12, 7: 12, 8: 12, 9: 12, 10: 12} |
| models: R14_ablation_ciciot_std same on every seed | đạt | ia-nz-skip-std |
| seeds: R14_ablation_unsw_std = [6, 7, 8, 9, 10] | đạt | [6, 7, 8, 9, 10] |
| records: R14_ablation_unsw_std equal per seed | đạt | {6: 10, 7: 10, 8: 10, 9: 10, 10: 10} |
| models: R14_ablation_unsw_std same on every seed | đạt | ia-nz-skip-std |
| seeds: R15_curves_ciciot = [6, 7, 8, 9, 10] | đạt | [6, 7, 8, 9, 10] |
| records: R15_curves_ciciot equal per seed | đạt | {6: 62, 7: 62, 8: 62, 9: 62, 10: 62} |
| models: R15_curves_ciciot same on every seed | đạt | dgsa, gat, gat-jac, gnnguard, ia-nz-skip, lipgat, mlp, sage |
| seeds: R15_curves_unsw = [6, 7, 8, 9, 10] | đạt | [6, 7, 8, 9, 10] |
| records: R15_curves_unsw equal per seed | đạt | {6: 62, 7: 62, 8: 62, 9: 62, 10: 62} |
| models: R15_curves_unsw same on every seed | đạt | dgsa, gat, gat-jac, gnnguard, ia-nz-skip, lipgat, mlp, sage |
| seeds: R16_diag_ciciot = [6, 7, 8, 9, 10] | đạt | [6, 7, 8, 9, 10] |
| records: R16_diag_ciciot equal per seed | đạt | {6: 174, 7: 174, 8: 174, 9: 174, 10: 174} |
| models: R16_diag_ciciot same on every seed | đạt | dgsa, dgsa-skip, gat, gat-at, gat-at-expl, gat-jac, gat-jac-skip, gnnguard, gnnguard-skip, ia-nz-skip, ia-nz-skip-at, knnz, lipgat, mlp, sage |
| seeds: R16_diag_unsw = [6, 7, 8, 9, 10] | đạt | [6, 7, 8, 9, 10] |
| records: R16_diag_unsw equal per seed | đạt | {6: 174, 7: 174, 8: 174, 9: 174, 10: 174} |
| models: R16_diag_unsw same on every seed | đạt | dgsa, dgsa-skip, gat, gat-at, gat-at-expl, gat-jac, gat-jac-skip, gnnguard, gnnguard-skip, ia-nz-skip, ia-nz-skip-at, knnz, lipgat, mlp, sage |
| reproducibility: R15 = R12 clean F1, ciciot gat | đạt | bit-identical |
| reproducibility: R15 = R12 clean F1, ciciot dgsa | đạt | bit-identical |
| reproducibility: R15 = R12 clean F1, ciciot ia-nz-skip | đạt | bit-identical |
| reproducibility: R15 = R12 clean F1, ciciot mlp | đạt | bit-identical |
| reproducibility: R15 = R12 clean F1, unsw gat | đạt | bit-identical |
| reproducibility: R15 = R12 clean F1, unsw dgsa | đạt | 0.814618 vs 0.814479 (gap 0.000139, GPU non-determinism) |
| reproducibility: R15 = R12 clean F1, unsw ia-nz-skip | đạt | bit-identical |
| reproducibility: R15 = R12 clean F1, unsw mlp | đạt | bit-identical |
| reproducibility: R16 = R12 clean F1, ciciot, 14 models | đạt | 14 bit-identical; largest gap 0.00000 (dgsa) |
| reproducibility: R16 = R12 clean F1, unsw, 14 models | đạt | 9 bit-identical; largest gap 0.00369 (gat-at-expl) |
| MLP + kNN(z) = MLP prediction, ciciot | đạt |  |
| MLP + kNN(z) = MLP prediction, unsw | đạt |  |
| table detection: CICIoT2023 MLP macro_f1 | đạt |  |
| table detection: CICIoT2023 MLP precision | đạt |  |
| table detection: CICIoT2023 MLP recall | đạt |  |
| table detection: UNSW-NB15 MLP macro_f1 | đạt |  |
| table detection: UNSW-NB15 MLP precision | đạt |  |
| table detection: UNSW-NB15 MLP recall | đạt |  |
| table detection: CICIoT2023 GraphSAGE macro_f1 | đạt |  |
| table detection: CICIoT2023 GraphSAGE precision | đạt |  |
| table detection: CICIoT2023 GraphSAGE recall | đạt |  |
| table detection: UNSW-NB15 GraphSAGE macro_f1 | đạt |  |
| table detection: UNSW-NB15 GraphSAGE precision | đạt |  |
| table detection: UNSW-NB15 GraphSAGE recall | đạt |  |
| table detection: CICIoT2023 GAT macro_f1 | đạt |  |
| table detection: CICIoT2023 GAT precision | đạt |  |
| table detection: CICIoT2023 GAT recall | đạt |  |
| table detection: UNSW-NB15 GAT macro_f1 | đạt |  |
| table detection: UNSW-NB15 GAT precision | đạt |  |
| table detection: UNSW-NB15 GAT recall | đạt |  |
| table detection: CICIoT2023 Jaccard-GAT macro_f1 | đạt |  |
| table detection: CICIoT2023 Jaccard-GAT precision | đạt |  |
| table detection: CICIoT2023 Jaccard-GAT recall | đạt |  |
| table detection: UNSW-NB15 Jaccard-GAT macro_f1 | đạt |  |
| table detection: UNSW-NB15 Jaccard-GAT precision | đạt |  |
| table detection: UNSW-NB15 Jaccard-GAT recall | đạt |  |
| table detection: CICIoT2023 GNNGuard macro_f1 | đạt |  |
| table detection: CICIoT2023 GNNGuard precision | đạt |  |
| table detection: CICIoT2023 GNNGuard recall | đạt |  |
| table detection: UNSW-NB15 GNNGuard macro_f1 | đạt |  |
| table detection: UNSW-NB15 GNNGuard precision | đạt |  |
| table detection: UNSW-NB15 GNNGuard recall | đạt |  |
| table detection: CICIoT2023 LipschitzNorm-GAT macro_f1 | đạt |  |
| table detection: CICIoT2023 LipschitzNorm-GAT precision | đạt |  |
| table detection: CICIoT2023 LipschitzNorm-GAT recall | đạt |  |
| table detection: UNSW-NB15 LipschitzNorm-GAT macro_f1 | đạt |  |
| table detection: UNSW-NB15 LipschitzNorm-GAT precision | đạt |  |
| table detection: UNSW-NB15 LipschitzNorm-GAT recall | đạt |  |
| table detection: CICIoT2023 Jaccard-GAT + self path macro_f1 | đạt |  |
| table detection: CICIoT2023 Jaccard-GAT + self path precision | đạt |  |
| table detection: CICIoT2023 Jaccard-GAT + self path recall | đạt |  |
| table detection: UNSW-NB15 Jaccard-GAT + self path macro_f1 | đạt |  |
| table detection: UNSW-NB15 Jaccard-GAT + self path precision | đạt |  |
| table detection: UNSW-NB15 Jaccard-GAT + self path recall | đạt |  |
| table detection: CICIoT2023 GNNGuard + self path macro_f1 | đạt |  |
| table detection: CICIoT2023 GNNGuard + self path precision | đạt |  |
| table detection: CICIoT2023 GNNGuard + self path recall | đạt |  |
| table detection: UNSW-NB15 GNNGuard + self path macro_f1 | đạt |  |
| table detection: UNSW-NB15 GNNGuard + self path precision | đạt |  |
| table detection: UNSW-NB15 GNNGuard + self path recall | đạt |  |
| table detection: CICIoT2023 DGSA-GAT macro_f1 | đạt |  |
| table detection: CICIoT2023 DGSA-GAT precision | đạt |  |
| table detection: CICIoT2023 DGSA-GAT recall | đạt |  |
| table detection: UNSW-NB15 DGSA-GAT macro_f1 | đạt |  |
| table detection: UNSW-NB15 DGSA-GAT precision | đạt |  |
| table detection: UNSW-NB15 DGSA-GAT recall | đạt |  |
| table detection: CICIoT2023 DGSA-GAT + self path macro_f1 | đạt |  |
| table detection: CICIoT2023 DGSA-GAT + self path precision | đạt |  |
| table detection: CICIoT2023 DGSA-GAT + self path recall | đạt |  |
| table detection: UNSW-NB15 DGSA-GAT + self path macro_f1 | đạt |  |
| table detection: UNSW-NB15 DGSA-GAT + self path precision | đạt |  |
| table detection: UNSW-NB15 DGSA-GAT + self path recall | đạt |  |
| table detection: CICIoT2023 IA-DGSA-GAT (ours) macro_f1 | đạt |  |
| table detection: CICIoT2023 IA-DGSA-GAT (ours) precision | đạt |  |
| table detection: CICIoT2023 IA-DGSA-GAT (ours) recall | đạt |  |
| table detection: UNSW-NB15 IA-DGSA-GAT (ours) macro_f1 | đạt |  |
| table detection: UNSW-NB15 IA-DGSA-GAT (ours) precision | đạt |  |
| table detection: UNSW-NB15 IA-DGSA-GAT (ours) recall | đạt |  |
| table detection: CICIoT2023 GAT + PGD-AT macro_f1 | đạt |  |
| table detection: CICIoT2023 GAT + PGD-AT precision | đạt |  |
| table detection: CICIoT2023 GAT + PGD-AT recall | đạt |  |
| table detection: UNSW-NB15 GAT + PGD-AT macro_f1 | đạt |  |
| table detection: UNSW-NB15 GAT + PGD-AT precision | đạt |  |
| table detection: UNSW-NB15 GAT + PGD-AT recall | đạt |  |
| table detection: CICIoT2023 GAT + PGD-AT + expl. reg. macro_f1 | đạt |  |
| table detection: CICIoT2023 GAT + PGD-AT + expl. reg. precision | đạt |  |
| table detection: CICIoT2023 GAT + PGD-AT + expl. reg. recall | đạt |  |
| table detection: UNSW-NB15 GAT + PGD-AT + expl. reg. macro_f1 | đạt |  |
| table detection: UNSW-NB15 GAT + PGD-AT + expl. reg. precision | đạt |  |
| table detection: UNSW-NB15 GAT + PGD-AT + expl. reg. recall | đạt |  |
| table detection: CICIoT2023 IA-DGSA-GAT + PGD-AT (ours) macro_f1 | đạt |  |
| table detection: CICIoT2023 IA-DGSA-GAT + PGD-AT (ours) precision | đạt |  |
| table detection: CICIoT2023 IA-DGSA-GAT + PGD-AT (ours) recall | đạt |  |
| table detection: UNSW-NB15 IA-DGSA-GAT + PGD-AT (ours) macro_f1 | đạt |  |
| table detection: UNSW-NB15 IA-DGSA-GAT + PGD-AT (ours) precision | đạt |  |
| table detection: UNSW-NB15 IA-DGSA-GAT + PGD-AT (ours) recall | đạt |  |
| table robustness: CICIoT2023 GAT edge_cross | đạt |  |
| table robustness: CICIoT2023 GAT edge_near | đạt |  |
| table robustness: CICIoT2023 GAT ev_expl | đạt |  |
| table robustness: CICIoT2023 GAT ev_M | đạt |  |
| table robustness: CICIoT2023 GAT ev_all | đạt |  |
| table robustness: UNSW-NB15 GAT edge_cross | đạt |  |
| table robustness: UNSW-NB15 GAT edge_near | đạt |  |
| table robustness: UNSW-NB15 GAT ev_expl | đạt |  |
| table robustness: UNSW-NB15 GAT ev_M | đạt |  |
| table robustness: UNSW-NB15 GAT ev_all | đạt |  |
| table robustness: CICIoT2023 Jaccard-GAT edge_cross | đạt |  |
| table robustness: CICIoT2023 Jaccard-GAT edge_near | đạt |  |
| table robustness: CICIoT2023 Jaccard-GAT ev_expl | đạt |  |
| table robustness: CICIoT2023 Jaccard-GAT ev_M | đạt |  |
| table robustness: CICIoT2023 Jaccard-GAT ev_all | đạt |  |
| table robustness: UNSW-NB15 Jaccard-GAT edge_cross | đạt |  |
| table robustness: UNSW-NB15 Jaccard-GAT edge_near | đạt |  |
| table robustness: UNSW-NB15 Jaccard-GAT ev_expl | đạt |  |
| table robustness: UNSW-NB15 Jaccard-GAT ev_M | đạt |  |
| table robustness: UNSW-NB15 Jaccard-GAT ev_all | đạt |  |
| table robustness: CICIoT2023 GNNGuard edge_cross | đạt |  |
| table robustness: CICIoT2023 GNNGuard edge_near | đạt |  |
| table robustness: CICIoT2023 GNNGuard ev_expl | đạt |  |
| table robustness: CICIoT2023 GNNGuard ev_M | đạt |  |
| table robustness: CICIoT2023 GNNGuard ev_all | đạt |  |
| table robustness: UNSW-NB15 GNNGuard edge_cross | đạt |  |
| table robustness: UNSW-NB15 GNNGuard edge_near | đạt |  |
| table robustness: UNSW-NB15 GNNGuard ev_expl | đạt |  |
| table robustness: UNSW-NB15 GNNGuard ev_M | đạt |  |
| table robustness: UNSW-NB15 GNNGuard ev_all | đạt |  |
| table robustness: CICIoT2023 LipschitzNorm-GAT edge_cross | đạt |  |
| table robustness: CICIoT2023 LipschitzNorm-GAT edge_near | đạt |  |
| table robustness: CICIoT2023 LipschitzNorm-GAT ev_expl | đạt |  |
| table robustness: CICIoT2023 LipschitzNorm-GAT ev_M | đạt |  |
| table robustness: CICIoT2023 LipschitzNorm-GAT ev_all | đạt |  |
| table robustness: UNSW-NB15 LipschitzNorm-GAT edge_cross | đạt |  |
| table robustness: UNSW-NB15 LipschitzNorm-GAT edge_near | đạt |  |
| table robustness: UNSW-NB15 LipschitzNorm-GAT ev_expl | đạt |  |
| table robustness: UNSW-NB15 LipschitzNorm-GAT ev_M | đạt |  |
| table robustness: UNSW-NB15 LipschitzNorm-GAT ev_all | đạt |  |
| table robustness: CICIoT2023 MLP + kNN(z) edge_cross | đạt |  |
| table robustness: CICIoT2023 MLP + kNN(z) edge_near | đạt |  |
| table robustness: CICIoT2023 MLP + kNN(z) ev_expl | đạt |  |
| table robustness: CICIoT2023 MLP + kNN(z) ev_M | đạt |  |
| table robustness: CICIoT2023 MLP + kNN(z) ev_all | đạt |  |
| table robustness: UNSW-NB15 MLP + kNN(z) edge_cross | đạt |  |
| table robustness: UNSW-NB15 MLP + kNN(z) edge_near | đạt |  |
| table robustness: UNSW-NB15 MLP + kNN(z) ev_expl | đạt |  |
| table robustness: UNSW-NB15 MLP + kNN(z) ev_M | đạt |  |
| table robustness: UNSW-NB15 MLP + kNN(z) ev_all | đạt |  |
| table robustness: CICIoT2023 DGSA-GAT edge_cross | đạt |  |
| table robustness: CICIoT2023 DGSA-GAT edge_near | đạt |  |
| table robustness: CICIoT2023 DGSA-GAT ev_expl | đạt |  |
| table robustness: CICIoT2023 DGSA-GAT ev_M | đạt |  |
| table robustness: CICIoT2023 DGSA-GAT ev_all | đạt |  |
| table robustness: UNSW-NB15 DGSA-GAT edge_cross | đạt |  |
| table robustness: UNSW-NB15 DGSA-GAT edge_near | đạt |  |
| table robustness: UNSW-NB15 DGSA-GAT ev_expl | đạt |  |
| table robustness: UNSW-NB15 DGSA-GAT ev_M | đạt |  |
| table robustness: UNSW-NB15 DGSA-GAT ev_all | đạt |  |
| table robustness: CICIoT2023 IA-DGSA-GAT (ours) edge_cross | đạt |  |
| table robustness: CICIoT2023 IA-DGSA-GAT (ours) edge_near | đạt |  |
| table robustness: CICIoT2023 IA-DGSA-GAT (ours) ev_expl | đạt |  |
| table robustness: CICIoT2023 IA-DGSA-GAT (ours) ev_M | đạt |  |
| table robustness: CICIoT2023 IA-DGSA-GAT (ours) ev_all | đạt |  |
| table robustness: UNSW-NB15 IA-DGSA-GAT (ours) edge_cross | đạt |  |
| table robustness: UNSW-NB15 IA-DGSA-GAT (ours) edge_near | đạt |  |
| table robustness: UNSW-NB15 IA-DGSA-GAT (ours) ev_expl | đạt |  |
| table robustness: UNSW-NB15 IA-DGSA-GAT (ours) ev_M | đạt |  |
| table robustness: UNSW-NB15 IA-DGSA-GAT (ours) ev_all | đạt |  |
| table robustness: CICIoT2023 GAT + PGD-AT edge_cross | đạt |  |
| table robustness: CICIoT2023 GAT + PGD-AT edge_near | đạt |  |
| table robustness: CICIoT2023 GAT + PGD-AT ev_expl | đạt |  |
| table robustness: CICIoT2023 GAT + PGD-AT ev_M | đạt |  |
| table robustness: CICIoT2023 GAT + PGD-AT ev_all | đạt |  |
| table robustness: UNSW-NB15 GAT + PGD-AT edge_cross | đạt |  |
| table robustness: UNSW-NB15 GAT + PGD-AT edge_near | đạt |  |
| table robustness: UNSW-NB15 GAT + PGD-AT ev_expl | đạt |  |
| table robustness: UNSW-NB15 GAT + PGD-AT ev_M | đạt |  |
| table robustness: UNSW-NB15 GAT + PGD-AT ev_all | đạt |  |
| table robustness: CICIoT2023 GAT + PGD-AT + expl. reg. edge_cross | đạt |  |
| table robustness: CICIoT2023 GAT + PGD-AT + expl. reg. edge_near | đạt |  |
| table robustness: CICIoT2023 GAT + PGD-AT + expl. reg. ev_expl | đạt |  |
| table robustness: CICIoT2023 GAT + PGD-AT + expl. reg. ev_M | đạt |  |
| table robustness: CICIoT2023 GAT + PGD-AT + expl. reg. ev_all | đạt |  |
| table robustness: UNSW-NB15 GAT + PGD-AT + expl. reg. edge_cross | đạt |  |
| table robustness: UNSW-NB15 GAT + PGD-AT + expl. reg. edge_near | đạt |  |
| table robustness: UNSW-NB15 GAT + PGD-AT + expl. reg. ev_expl | đạt |  |
| table robustness: UNSW-NB15 GAT + PGD-AT + expl. reg. ev_M | đạt |  |
| table robustness: UNSW-NB15 GAT + PGD-AT + expl. reg. ev_all | đạt |  |
| table robustness: CICIoT2023 IA-DGSA-GAT + PGD-AT (ours) edge_cross | đạt |  |
| table robustness: CICIoT2023 IA-DGSA-GAT + PGD-AT (ours) edge_near | đạt |  |
| table robustness: CICIoT2023 IA-DGSA-GAT + PGD-AT (ours) ev_expl | đạt |  |
| table robustness: CICIoT2023 IA-DGSA-GAT + PGD-AT (ours) ev_M | đạt |  |
| table robustness: CICIoT2023 IA-DGSA-GAT + PGD-AT (ours) ev_all | đạt |  |
| table robustness: UNSW-NB15 IA-DGSA-GAT + PGD-AT (ours) edge_cross | đạt |  |
| table robustness: UNSW-NB15 IA-DGSA-GAT + PGD-AT (ours) edge_near | đạt |  |
| table robustness: UNSW-NB15 IA-DGSA-GAT + PGD-AT (ours) ev_expl | đạt |  |
| table robustness: UNSW-NB15 IA-DGSA-GAT + PGD-AT (ours) ev_M | đạt |  |
| table robustness: UNSW-NB15 IA-DGSA-GAT + PGD-AT (ours) ev_all | đạt |  |
| table stability: CICIoT2023 GAT feature | đạt |  |
| table stability: CICIoT2023 GAT explanation fixed graph | đạt |  |
| table stability: CICIoT2023 GAT top-3 | đạt |  |
| table stability: CICIoT2023 GAT explanation | đạt |  |
| table stability: UNSW-NB15 GAT feature | đạt |  |
| table stability: UNSW-NB15 GAT explanation fixed graph | đạt |  |
| table stability: UNSW-NB15 GAT top-3 | đạt |  |
| table stability: UNSW-NB15 GAT explanation | đạt |  |
| table stability: CICIoT2023 Jaccard-GAT feature | đạt |  |
| table stability: CICIoT2023 Jaccard-GAT explanation fixed graph | đạt |  |
| table stability: CICIoT2023 Jaccard-GAT top-3 | đạt |  |
| table stability: CICIoT2023 Jaccard-GAT explanation | đạt |  |
| table stability: UNSW-NB15 Jaccard-GAT feature | đạt |  |
| table stability: UNSW-NB15 Jaccard-GAT explanation fixed graph | đạt |  |
| table stability: UNSW-NB15 Jaccard-GAT top-3 | đạt |  |
| table stability: UNSW-NB15 Jaccard-GAT explanation | đạt |  |
| table stability: CICIoT2023 GNNGuard feature | đạt |  |
| table stability: CICIoT2023 GNNGuard explanation fixed graph | đạt |  |
| table stability: CICIoT2023 GNNGuard top-3 | đạt |  |
| table stability: CICIoT2023 GNNGuard explanation | đạt |  |
| table stability: UNSW-NB15 GNNGuard feature | đạt |  |
| table stability: UNSW-NB15 GNNGuard explanation fixed graph | đạt |  |
| table stability: UNSW-NB15 GNNGuard top-3 | đạt |  |
| table stability: UNSW-NB15 GNNGuard explanation | đạt |  |
| table stability: CICIoT2023 LipschitzNorm-GAT feature | đạt |  |
| table stability: CICIoT2023 LipschitzNorm-GAT explanation fixed graph | đạt |  |
| table stability: CICIoT2023 LipschitzNorm-GAT top-3 | đạt |  |
| table stability: CICIoT2023 LipschitzNorm-GAT explanation | đạt |  |
| table stability: UNSW-NB15 LipschitzNorm-GAT feature | đạt |  |
| table stability: UNSW-NB15 LipschitzNorm-GAT explanation fixed graph | đạt |  |
| table stability: UNSW-NB15 LipschitzNorm-GAT top-3 | đạt |  |
| table stability: UNSW-NB15 LipschitzNorm-GAT explanation | đạt |  |
| table stability: CICIoT2023 DGSA-GAT feature | đạt |  |
| table stability: CICIoT2023 DGSA-GAT explanation fixed graph | đạt |  |
| table stability: CICIoT2023 DGSA-GAT top-3 | đạt |  |
| table stability: CICIoT2023 DGSA-GAT explanation | đạt |  |
| table stability: UNSW-NB15 DGSA-GAT feature | đạt |  |
| table stability: UNSW-NB15 DGSA-GAT explanation fixed graph | đạt |  |
| table stability: UNSW-NB15 DGSA-GAT top-3 | đạt |  |
| table stability: UNSW-NB15 DGSA-GAT explanation | đạt |  |
| table stability: CICIoT2023 Jaccard-GAT + self path feature | đạt |  |
| table stability: CICIoT2023 Jaccard-GAT + self path explanation fixed graph | đạt |  |
| table stability: CICIoT2023 Jaccard-GAT + self path top-3 | đạt |  |
| table stability: CICIoT2023 Jaccard-GAT + self path explanation | đạt |  |
| table stability: UNSW-NB15 Jaccard-GAT + self path feature | đạt |  |
| table stability: UNSW-NB15 Jaccard-GAT + self path explanation fixed graph | đạt |  |
| table stability: UNSW-NB15 Jaccard-GAT + self path top-3 | đạt |  |
| table stability: UNSW-NB15 Jaccard-GAT + self path explanation | đạt |  |
| table stability: CICIoT2023 GNNGuard + self path feature | đạt |  |
| table stability: CICIoT2023 GNNGuard + self path explanation fixed graph | đạt |  |
| table stability: CICIoT2023 GNNGuard + self path top-3 | đạt |  |
| table stability: CICIoT2023 GNNGuard + self path explanation | đạt |  |
| table stability: UNSW-NB15 GNNGuard + self path feature | đạt |  |
| table stability: UNSW-NB15 GNNGuard + self path explanation fixed graph | đạt |  |
| table stability: UNSW-NB15 GNNGuard + self path top-3 | đạt |  |
| table stability: UNSW-NB15 GNNGuard + self path explanation | đạt |  |
| table stability: CICIoT2023 DGSA-GAT + self path feature | đạt |  |
| table stability: CICIoT2023 DGSA-GAT + self path explanation fixed graph | đạt |  |
| table stability: CICIoT2023 DGSA-GAT + self path top-3 | đạt |  |
| table stability: CICIoT2023 DGSA-GAT + self path explanation | đạt |  |
| table stability: UNSW-NB15 DGSA-GAT + self path feature | đạt |  |
| table stability: UNSW-NB15 DGSA-GAT + self path explanation fixed graph | đạt |  |
| table stability: UNSW-NB15 DGSA-GAT + self path top-3 | đạt |  |
| table stability: UNSW-NB15 DGSA-GAT + self path explanation | đạt |  |
| table stability: CICIoT2023 GAT + PGD-AT feature | đạt |  |
| table stability: CICIoT2023 GAT + PGD-AT explanation fixed graph | đạt |  |
| table stability: CICIoT2023 GAT + PGD-AT top-3 | đạt |  |
| table stability: CICIoT2023 GAT + PGD-AT explanation | đạt |  |
| table stability: UNSW-NB15 GAT + PGD-AT feature | đạt |  |
| table stability: UNSW-NB15 GAT + PGD-AT explanation fixed graph | đạt |  |
| table stability: UNSW-NB15 GAT + PGD-AT top-3 | đạt |  |
| table stability: UNSW-NB15 GAT + PGD-AT explanation | đạt |  |
| table stability: CICIoT2023 GAT + PGD-AT + expl. reg. feature | đạt |  |
| table stability: CICIoT2023 GAT + PGD-AT + expl. reg. explanation fixed graph | đạt |  |
| table stability: CICIoT2023 GAT + PGD-AT + expl. reg. top-3 | đạt |  |
| table stability: CICIoT2023 GAT + PGD-AT + expl. reg. explanation | đạt |  |
| table stability: UNSW-NB15 GAT + PGD-AT + expl. reg. feature | đạt |  |
| table stability: UNSW-NB15 GAT + PGD-AT + expl. reg. explanation fixed graph | đạt |  |
| table stability: UNSW-NB15 GAT + PGD-AT + expl. reg. top-3 | đạt |  |
| table stability: UNSW-NB15 GAT + PGD-AT + expl. reg. explanation | đạt |  |
| table stability: CICIoT2023 MLP + kNN(z) feature | đạt |  |
| table stability: CICIoT2023 MLP + kNN(z) explanation fixed graph | đạt |  |
| table stability: CICIoT2023 MLP + kNN(z) top-3 | đạt |  |
| table stability: CICIoT2023 MLP + kNN(z) explanation | đạt |  |
| table stability: UNSW-NB15 MLP + kNN(z) feature | đạt |  |
| table stability: UNSW-NB15 MLP + kNN(z) explanation fixed graph | đạt |  |
| table stability: UNSW-NB15 MLP + kNN(z) top-3 | đạt |  |
| table stability: UNSW-NB15 MLP + kNN(z) explanation | đạt |  |
| table stability: CICIoT2023 IA-DGSA-GAT (ours) feature | đạt |  |
| table stability: CICIoT2023 IA-DGSA-GAT (ours) explanation fixed graph | đạt |  |
| table stability: CICIoT2023 IA-DGSA-GAT (ours) top-3 | đạt |  |
| table stability: CICIoT2023 IA-DGSA-GAT (ours) explanation | đạt |  |
| table stability: UNSW-NB15 IA-DGSA-GAT (ours) feature | đạt |  |
| table stability: UNSW-NB15 IA-DGSA-GAT (ours) explanation fixed graph | đạt |  |
| table stability: UNSW-NB15 IA-DGSA-GAT (ours) top-3 | đạt |  |
| table stability: UNSW-NB15 IA-DGSA-GAT (ours) explanation | đạt |  |
| table stability: CICIoT2023 IA-DGSA-GAT + PGD-AT (ours) feature | đạt |  |
| table stability: CICIoT2023 IA-DGSA-GAT + PGD-AT (ours) explanation fixed graph | đạt |  |
| table stability: CICIoT2023 IA-DGSA-GAT + PGD-AT (ours) top-3 | đạt |  |
| table stability: CICIoT2023 IA-DGSA-GAT + PGD-AT (ours) explanation | đạt |  |
| table stability: UNSW-NB15 IA-DGSA-GAT + PGD-AT (ours) feature | đạt |  |
| table stability: UNSW-NB15 IA-DGSA-GAT + PGD-AT (ours) explanation fixed graph | đạt |  |
| table stability: UNSW-NB15 IA-DGSA-GAT + PGD-AT (ours) top-3 | đạt |  |
| table stability: UNSW-NB15 IA-DGSA-GAT + PGD-AT (ours) explanation | đạt |  |
| table faithfulness: CICIoT2023 GAT k=1 | đạt |  |
| table faithfulness: CICIoT2023 GAT entropy | đạt |  |
| table faithfulness: CICIoT2023 GAT k=2 | đạt |  |
| table faithfulness: CICIoT2023 GAT entropy | đạt |  |
| table faithfulness: CICIoT2023 GAT k=3 | đạt |  |
| table faithfulness: CICIoT2023 GAT entropy | đạt |  |
| table faithfulness: UNSW-NB15 GAT k=1 | đạt |  |
| table faithfulness: UNSW-NB15 GAT entropy | đạt |  |
| table faithfulness: UNSW-NB15 GAT k=2 | đạt |  |
| table faithfulness: UNSW-NB15 GAT entropy | đạt |  |
| table faithfulness: UNSW-NB15 GAT k=3 | đạt |  |
| table faithfulness: UNSW-NB15 GAT entropy | đạt |  |
| table faithfulness: CICIoT2023 Jaccard-GAT k=1 | đạt |  |
| table faithfulness: CICIoT2023 Jaccard-GAT entropy | đạt |  |
| table faithfulness: CICIoT2023 Jaccard-GAT k=2 | đạt |  |
| table faithfulness: CICIoT2023 Jaccard-GAT entropy | đạt |  |
| table faithfulness: CICIoT2023 Jaccard-GAT k=3 | đạt |  |
| table faithfulness: CICIoT2023 Jaccard-GAT entropy | đạt |  |
| table faithfulness: UNSW-NB15 Jaccard-GAT k=1 | đạt |  |
| table faithfulness: UNSW-NB15 Jaccard-GAT entropy | đạt |  |
| table faithfulness: UNSW-NB15 Jaccard-GAT k=2 | đạt |  |
| table faithfulness: UNSW-NB15 Jaccard-GAT entropy | đạt |  |
| table faithfulness: UNSW-NB15 Jaccard-GAT k=3 | đạt |  |
| table faithfulness: UNSW-NB15 Jaccard-GAT entropy | đạt |  |
| table faithfulness: CICIoT2023 GNNGuard k=1 | đạt |  |
| table faithfulness: CICIoT2023 GNNGuard entropy | đạt |  |
| table faithfulness: CICIoT2023 GNNGuard k=2 | đạt |  |
| table faithfulness: CICIoT2023 GNNGuard entropy | đạt |  |
| table faithfulness: CICIoT2023 GNNGuard k=3 | đạt |  |
| table faithfulness: CICIoT2023 GNNGuard entropy | đạt |  |
| table faithfulness: UNSW-NB15 GNNGuard k=1 | đạt |  |
| table faithfulness: UNSW-NB15 GNNGuard entropy | đạt |  |
| table faithfulness: UNSW-NB15 GNNGuard k=2 | đạt |  |
| table faithfulness: UNSW-NB15 GNNGuard entropy | đạt |  |
| table faithfulness: UNSW-NB15 GNNGuard k=3 | đạt |  |
| table faithfulness: UNSW-NB15 GNNGuard entropy | đạt |  |
| table faithfulness: CICIoT2023 LipschitzNorm-GAT k=1 | đạt |  |
| table faithfulness: CICIoT2023 LipschitzNorm-GAT entropy | đạt |  |
| table faithfulness: CICIoT2023 LipschitzNorm-GAT k=2 | đạt |  |
| table faithfulness: CICIoT2023 LipschitzNorm-GAT entropy | đạt |  |
| table faithfulness: CICIoT2023 LipschitzNorm-GAT k=3 | đạt |  |
| table faithfulness: CICIoT2023 LipschitzNorm-GAT entropy | đạt |  |
| table faithfulness: UNSW-NB15 LipschitzNorm-GAT k=1 | đạt |  |
| table faithfulness: UNSW-NB15 LipschitzNorm-GAT entropy | đạt |  |
| table faithfulness: UNSW-NB15 LipschitzNorm-GAT k=2 | đạt |  |
| table faithfulness: UNSW-NB15 LipschitzNorm-GAT entropy | đạt |  |
| table faithfulness: UNSW-NB15 LipschitzNorm-GAT k=3 | đạt |  |
| table faithfulness: UNSW-NB15 LipschitzNorm-GAT entropy | đạt |  |
| table faithfulness: CICIoT2023 DGSA-GAT k=1 | đạt |  |
| table faithfulness: CICIoT2023 DGSA-GAT entropy | đạt |  |
| table faithfulness: CICIoT2023 DGSA-GAT k=2 | đạt |  |
| table faithfulness: CICIoT2023 DGSA-GAT entropy | đạt |  |
| table faithfulness: CICIoT2023 DGSA-GAT k=3 | đạt |  |
| table faithfulness: CICIoT2023 DGSA-GAT entropy | đạt |  |
| table faithfulness: UNSW-NB15 DGSA-GAT k=1 | đạt |  |
| table faithfulness: UNSW-NB15 DGSA-GAT entropy | đạt |  |
| table faithfulness: UNSW-NB15 DGSA-GAT k=2 | đạt |  |
| table faithfulness: UNSW-NB15 DGSA-GAT entropy | đạt |  |
| table faithfulness: UNSW-NB15 DGSA-GAT k=3 | đạt |  |
| table faithfulness: UNSW-NB15 DGSA-GAT entropy | đạt |  |
| table faithfulness: CICIoT2023 MLP + kNN(z) k=1 | đạt |  |
| table faithfulness: CICIoT2023 MLP + kNN(z) entropy | đạt |  |
| table faithfulness: CICIoT2023 MLP + kNN(z) k=2 | đạt |  |
| table faithfulness: CICIoT2023 MLP + kNN(z) entropy | đạt |  |
| table faithfulness: CICIoT2023 MLP + kNN(z) k=3 | đạt |  |
| table faithfulness: CICIoT2023 MLP + kNN(z) entropy | đạt |  |
| table faithfulness: UNSW-NB15 MLP + kNN(z) k=1 | đạt |  |
| table faithfulness: UNSW-NB15 MLP + kNN(z) entropy | đạt |  |
| table faithfulness: UNSW-NB15 MLP + kNN(z) k=2 | đạt |  |
| table faithfulness: UNSW-NB15 MLP + kNN(z) entropy | đạt |  |
| table faithfulness: UNSW-NB15 MLP + kNN(z) k=3 | đạt |  |
| table faithfulness: UNSW-NB15 MLP + kNN(z) entropy | đạt |  |
| table faithfulness: CICIoT2023 IA-DGSA-GAT (ours) k=1 | đạt |  |
| table faithfulness: CICIoT2023 IA-DGSA-GAT (ours) entropy | đạt |  |
| table faithfulness: CICIoT2023 IA-DGSA-GAT (ours) k=2 | đạt |  |
| table faithfulness: CICIoT2023 IA-DGSA-GAT (ours) entropy | đạt |  |
| table faithfulness: CICIoT2023 IA-DGSA-GAT (ours) k=3 | đạt |  |
| table faithfulness: CICIoT2023 IA-DGSA-GAT (ours) entropy | đạt |  |
| table faithfulness: UNSW-NB15 IA-DGSA-GAT (ours) k=1 | đạt |  |
| table faithfulness: UNSW-NB15 IA-DGSA-GAT (ours) entropy | đạt |  |
| table faithfulness: UNSW-NB15 IA-DGSA-GAT (ours) k=2 | đạt |  |
| table faithfulness: UNSW-NB15 IA-DGSA-GAT (ours) entropy | đạt |  |
| table faithfulness: UNSW-NB15 IA-DGSA-GAT (ours) k=3 | đạt |  |
| table faithfulness: UNSW-NB15 IA-DGSA-GAT (ours) entropy | đạt |  |
| invariance: max per-run JS of the final model under attacks on M | đạt | 3.26e-09 |
