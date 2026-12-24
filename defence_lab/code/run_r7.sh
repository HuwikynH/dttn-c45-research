#!/usr/bin/env bash
# R7: published-defence comparison on CICIoT2023 then UNSW-NB15 (seeds 6-10).
set -euo pipefail
cd "$(dirname "$0")/../.."
COMMON="gat=model:gat sage=model:sage mlp=model:mlp gat-jac=model:gat,purify:0.01 gnnguard=model:gnnguard lipgat=model:lipgat dgsa=model:dgsa-gat ia-dgsa=model:dgsa-gat,graph:inv,att:inv"
SEEDS="6 7 8 9 10" PAR=3 FAITH=1 ATTACKS="valid:1.0 linfM:0.25 explM:0.25 linf:0.25" \
  defence_lab/code/run_round.sh R7_published_ciciot $COMMON \
  gat-at=model:gat,at:0.25 gat-at-expl=model:gat,at:0.25,expl:10 ia-dgsa-at=model:dgsa-gat,graph:inv,att:inv,at:0.25
SEEDS="6 7 8 9 10" PAR=3 FAITH=1 CONFIG=configs/paper_unsw_v2.yaml FEATURE_SET=unsw SET="epochs=1000 patience=50" \
  ATTACKS="linfM:0.1 linfM:0.25 explM:0.25 linf:0.1" \
  defence_lab/code/run_round.sh R7_published_unsw $COMMON \
  gat-at=model:gat,at:0.1 gat-at-expl=model:gat,at:0.1,expl:10 ia-dgsa-at=model:dgsa-gat,graph:inv,att:inv,at:0.1
