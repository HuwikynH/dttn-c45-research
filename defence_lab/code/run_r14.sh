#!/usr/bin/env bash
# R14: ablation for the paper, seeds 6-10, both datasets, final protocol.
set -euo pipefail
cd "$(dirname "$0")/../.."
A="dgsa=model:dgsa-gat dgsa-inv-nz=model:dgsa-gat,graph:inv,tau:nz ia-nz=model:dgsa-gat,graph:inv,att:inv,tau:nz ia-nz-skip=model:dgsa-gat,graph:inv,att:inv,tau:nz,skip:1 ia-gat-nz-skip=model:gat,graph:inv,att:inv,tau:nz,skip:1"
F="ia-nz-skip-std=model:dgsa-gat,graph:inv,att:inv,tau:nz,skip:1"
U="CONFIG=configs/paper_unsw_v2.yaml"
env SEEDS="6 7 8 9 10" PAR=3 FAITH=1 FEATURE_SET=ciciot_cons ATTACKS="valid:1.0 linfM:0.25 explM:0.25" defence_lab/code/run_round.sh R14_ablation_ciciot $A
env SEEDS="6 7 8 9 10" PAR=3 FAITH=1 FEATURE_SET=ciciot ATTACKS="valid:1.0 linfM:0.25 explM:0.25 explX:0.25" defence_lab/code/run_round.sh R14_ablation_ciciot_std $F
env SEEDS="6 7 8 9 10" PAR=3 FAITH=1 $U FEATURE_SET=unsw_cons SET="epochs=1000 patience=50" ATTACKS="linfM:0.25 explM:0.25" defence_lab/code/run_round.sh R14_ablation_unsw $A
env SEEDS="6 7 8 9 10" PAR=3 FAITH=1 $U FEATURE_SET=unsw SET="epochs=1000 patience=50" ATTACKS="linfM:0.25 explM:0.25 explX:0.25" defence_lab/code/run_round.sh R14_ablation_unsw_std $F
echo "R14 ALL DONE" > defence_lab/results/r14_done.flag
