#!/usr/bin/env bash
# R15 (descriptive, seeds 6-10): training curves, edge-injection budgets 1/5/10%, deletion test k=1..3.
set -euo pipefail
cd "$(dirname "$0")/../.."
V="gat=model:gat sage=model:sage mlp=model:mlp gnnguard=model:gnnguard lipgat=model:lipgat dgsa=model:dgsa-gat ia-nz-skip=model:dgsa-gat,graph:inv,att:inv,tau:nz,skip:1"
env SEEDS="6 7 8 9 10" PAR=3 FAITH=1 FAITH_K="1 2 3" EDGE_BUDGETS="0.01 0.05 0.1" CURVES=1 FEATURE_SET=ciciot_cons ATTACKS="none" \
  defence_lab/code/run_round.sh R15_curves_ciciot $V gat-jac=model:gat,purify:0.01
env SEEDS="6 7 8 9 10" PAR=3 FAITH=1 FAITH_K="1 2 3" EDGE_BUDGETS="0.01 0.05 0.1" CURVES=1 CONFIG=configs/paper_unsw_v2.yaml \
  FEATURE_SET=unsw_cons SET="epochs=1000 patience=50" ATTACKS="none" \
  defence_lab/code/run_round.sh R15_curves_unsw $V gat-jac=model:gat,purify:0.1
echo "R15 ALL DONE" > defence_lab/results/r15_done.flag
