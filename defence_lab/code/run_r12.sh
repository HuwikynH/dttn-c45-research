#!/usr/bin/env bash
# R12: confirmation of IA-DGSA-GAT + self-only MLP skip (tau:nz, conservative sets) vs tuned published defences.
set -euo pipefail
cd "$(dirname "$0")/../.."
B="gat=model:gat sage=model:sage mlp=model:mlp lipgat=model:lipgat gnnguard=model:gnnguard gnnguard-skip=model:gnnguard,skip:1 dgsa=model:dgsa-gat dgsa-skip=model:dgsa-gat,skip:1 ia-nz-skip=model:dgsa-gat,graph:inv,att:inv,tau:nz,skip:1"
env SEEDS="6 7 8 9 10" PAR=3 FAITH=1 FEATURE_SET=ciciot_cons ATTACKS="valid:1.0 linfM:0.25 explM:0.25 linf:0.25" \
  defence_lab/code/run_round.sh R12_final_ciciot $B gat-jac=model:gat,purify:0.01 gat-jac-skip=model:gat,purify:0.01,skip:1 \
  gat-at=model:gat,at:0.25 gat-at-expl=model:gat,at:0.25,expl:1 ia-nz-skip-at=model:dgsa-gat,graph:inv,att:inv,tau:nz,skip:1,at:0.25
env SEEDS="6 7 8 9 10" PAR=3 FAITH=1 CONFIG=configs/paper_unsw_v2.yaml FEATURE_SET=unsw_cons SET="epochs=1000 patience=50" \
  ATTACKS="linfM:0.1 linfM:0.25 explM:0.25 linf:0.1" \
  defence_lab/code/run_round.sh R12_final_unsw $B gat-jac=model:gat,purify:0.1 gat-jac-skip=model:gat,purify:0.1,skip:1 \
  gat-at=model:gat,at:0.1 gat-at-expl=model:gat,at:0.1,expl:100 ia-nz-skip-at=model:dgsa-gat,graph:inv,att:inv,tau:nz,skip:1,at:0.1
