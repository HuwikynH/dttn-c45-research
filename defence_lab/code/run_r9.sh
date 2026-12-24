#!/usr/bin/env bash
# R9: confirmation of the final configuration (tau:nz + conservative feature sets) vs tuned published defences.
set -euo pipefail
cd "$(dirname "$0")/../.."
COMMON="gat=model:gat sage=model:sage mlp=model:mlp gnnguard=model:gnnguard,thr:0.1 lipgat=model:lipgat dgsa=model:dgsa-gat ia-dgsa-nz=model:dgsa-gat,graph:inv,att:inv,tau:nz"
env SEEDS="6 7 8 9 10" PAR=3 FAITH=1 FEATURE_SET=ciciot_cons ATTACKS="valid:1.0 linfM:0.25 explM:0.25 linf:0.25" \
  defence_lab/code/run_round.sh R9_final_ciciot $COMMON gat-jac=model:gat,purify:0.01 \
  gat-at=model:gat,at:0.25 gat-at-expl=model:gat,at:0.25,expl:1 ia-dgsa-nz-at=model:dgsa-gat,graph:inv,att:inv,tau:nz,at:0.25
env SEEDS="6 7 8 9 10" PAR=3 FAITH=1 CONFIG=configs/paper_unsw_v2.yaml FEATURE_SET=unsw_cons SET="epochs=1000 patience=50" \
  ATTACKS="linfM:0.1 linfM:0.25 explM:0.25 linf:0.1" \
  defence_lab/code/run_round.sh R9_final_unsw $COMMON gat-jac=model:gat,purify:0.1 \
  gat-at=model:gat,at:0.1 gat-at-expl=model:gat,at:0.1,expl:100 ia-dgsa-nz-at=model:dgsa-gat,graph:inv,att:inv,tau:nz,at:0.1
