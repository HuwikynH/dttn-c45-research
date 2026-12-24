#!/usr/bin/env bash
# R11 (development seeds 1-5): self-only MLP skip path for IA-DGSA-GAT and, for fairness, for the baselines.
set -euo pipefail
cd "$(dirname "$0")/../.."
V="ia-nz=model:dgsa-gat,graph:inv,att:inv,tau:nz ia-nz-skip=model:dgsa-gat,graph:inv,att:inv,tau:nz,skip:1 ia-nz-skip-b03=model:dgsa-gat,graph:inv,att:inv,tau:nz,skip:1,bmin:0.3 dgsa=model:dgsa-gat dgsa-skip=model:dgsa-gat,skip:1 gnnguard=model:gnnguard gnnguard-skip=model:gnnguard,skip:1 mlp=model:mlp"
env SEEDS="1 2 3 4 5" PAR=3 FAITH=1 CONFIG=configs/paper_unsw_v2.yaml FEATURE_SET=unsw_cons SET="epochs=1000 patience=50" \
  ATTACKS="linfM:0.25 explM:0.25 linf:0.1" defence_lab/code/run_round.sh R11_skip_unsw $V \
  gat-jac=model:gat,purify:0.1 gat-jac-skip=model:gat,purify:0.1,skip:1
env SEEDS="1 2 3 4 5" PAR=3 FAITH=1 FEATURE_SET=ciciot_cons ATTACKS="valid:1.0 linfM:0.25 explM:0.25" \
  defence_lab/code/run_round.sh R11_skip_ciciot $V gat-jac=model:gat,purify:0.01 gat-jac-skip=model:gat,purify:0.01,skip:1
